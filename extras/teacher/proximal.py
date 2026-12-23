"""Student-driven self-teaching. PPO minibatch arithmetic follows the vendored
SB3 PPO implementation (MIT). PPD uses Eq. 2 of Spigler, TMLR 2025.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic,process_time

import gymnasium as gym
import mujoco
import numpy as np
import stable_baselines3 as sb
from stable_baselines3.common.vec_env import DummyVecEnv
import torch
from torch.nn import functional as F

from academy.environment import Lesson
from academy.train import sha
from academy.analysis import save
from academy.export import fingerprint
from teacher import relay as r
from clinic import sight

VENUE = "13ad8b34b707b5723244286cd46718b4d4c412100b5f1ebef90761376ec42c94"
assert sha(Path(sight.__file__))==VENUE
METHODS = ("ppo","copy","anchor","ppd")
# Coefficients of clipped surrogate, ordinary KL and ratio-weighted KL.
MULTIPLIER = {"ppo":(1.,0.,0.),"copy":(0.,1.,0.),"anchor":(1.,.5,0.),"ppd":(1.,0.,.5)}
SEED = 86421
ROUNDS = 16
LANES = 8
SETTINGS = dict(n_steps=256,batch_size=512,n_epochs=6,gamma=.998,learning_rate=.00002,
                gae_lambda=.995,clip_range=.16,ent_coef=0.,vf_coef=.5,max_grad_norm=.5,
                normalize_advantage=True,use_sde=False,target_kl=None,clip_range_vf=None,device="cpu")
SIZE = LANES*SETTINGS["n_steps"]


def initial(seed,lane,episode):
    # Arithmetic blocks are disjoint for these pilot values even with one-step falls.
    assert 0<=episode<=4096 and 0<=lane<LANES
    return 108000000+(seed-SEED)*100000+lane*10000+episode


class Phase(gym.Env):
    def __init__(self,seed,lane):
        self.source,self.lane = seed,lane
        self.body = Lesson(record=True,version=2)
        self.action_space = self.body.action_space
        self.observation_space = gym.spaces.Box(-np.inf,np.inf,(413,),np.float32)
        self.episodes = self.commands = self.contacts = self.falls = self.completed = 0

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        key = initial(self.source,self.lane,self.episodes)
        self.body.begin("race",key)
        self.episodes += 1
        self.reader = sight.Senses(self.body)
        return self.reader.readout.obs(),{}

    def step(self,action):
        n = len(self.body.hits)
        _,reward,end,truncated,info = self.body.step(action)
        self.commands += 1
        self.reader.after_step()
        self.falls += int(self.body.fallen)
        self.contacts += len(self.body.hits)-n
        self.completed += int(end)
        assert not truncated and self.body.t<=1500
        return self.reader.readout.obs(),reward,end,truncated,info


def forward_kl(guide,student,x,log_sigma):
    """Forward KL from the frozen diagonal Normal to the current diagonal Normal."""
    with torch.no_grad():
        target = r.raw(guide,x)
    d = 2.*(guide["log_std"]-log_sigma)
    bias = (student-target)*(-log_sigma).exp()
    return .5*(torch.expm1(d)-d+bias.square()).sum(-1)


def auxiliary(kl,ratio,eps):
    return kl.mean(),(kl*torch.clamp_min(ratio,1.-eps)).mean()


def tensors_digest(items):
    return fingerprint(p.detach().cpu().numpy() for p in items)


def signature(model):
    d = model.policy.state_dict()
    return dict(actor=tensors_digest(d[k] for k in r.ACTOR),
                critic=tensors_digest(v for k,v in d.items() if k not in r.ACTOR),
                optimizer_steps=int(next(iter(model.policy.optimizer.state.values()))["step"])
                if model.policy.optimizer.state else 0)


def sources():
    return {k:sha(p) for k,p in {"guide":r.LIBRARY/"ages.json","source":Path(__file__),
                                 "rules":r.HERE/"SPRINT.md","race":Path(r.__file__),
                                 "body":r.WALK_XML,"reader":Path(sight.__file__),
                                 "vendor":Path(sb.__file__).parent/"ppo/ppo.py"}.items()}


class Learner(sb.PPO):
    def train(self):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        w = MULTIPLIER[self.method]
        teacher = r.weights("early")
        eps = self.clip_range(self._current_progress_remaining)
        assert eps==.16 and self.policy.optimizer.param_groups[0]["lr"]==.00002
        data = self.rollout_buffer
        assert data.full and np.isfinite(data.returns).all()
        signal = sha256(data.observations.tobytes()+data.actions.tobytes()+data.rewards.tobytes()).hexdigest()
        numbers = []
        for _ in range(self.n_epochs):
            for batch in data.get(self.batch_size):
                x = batch.observations
                v,lp,ent = self.policy.evaluate_actions(x,batch.actions)
                actor = self.policy.action_dist.distribution
                assert actor.loc.shape==(512,6)
                adv = batch.advantages
                adv = (adv-adv.mean())/(adv.std()+1e-8)
                ratio = torch.exp(lp-batch.old_log_prob)
                pg = -torch.minimum(adv*ratio,adv*ratio.clamp(1.-eps,1.+eps)).mean()
                val = F.mse_loss(batch.returns,v.flatten())
                old_student = forward_kl(teacher,actor.loc,x,self.policy.log_std)
                base,weighted = auxiliary(old_student,ratio,eps)
                loss = (w[0]*pg+w[1]*base+w[2]*weighted+self.ent_coef*(-ent.mean())+self.vf_coef*val)
                self.policy.optimizer.zero_grad()
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(self.policy.parameters(),self.max_grad_norm)
                self.policy.optimizer.step()
                with torch.no_grad():
                    approx_kl = (ratio-1.-(lp-batch.old_log_prob)).mean()
                    clip = ((ratio-1.).abs()>eps).float().mean()
                    numbers.append([v.item() for v in (pg,val,base,weighted,approx_kl,clip,norm)])
            self._n_updates += 1
        assert len(numbers)==24 and np.isfinite(numbers).all()
        info = dict(zip(("pg","value","kl","weighted","ratio_kl","clip","norm"),np.mean(numbers,axis=0)))
        for key in ("completed","contacts","falls"):
            info[key] = sum(getattr(e,key) for e in self.env.envs)
        self.history.append(dict(rollout=len(self.history)+1,steps=self.num_timesteps,
                                 saturation=np.mean(abs(data.actions)>1),reward=np.mean(data.rewards),
                                 std=self.policy.log_std.exp().mean().item(),stream=signal,**info))


def build(start,method,seed,stock=False):
    env = DummyVecEnv([lambda i=i:Phase(seed,i) for i in range(LANES)])
    net = dict(net_arch=dict(pi=[64,64],vf=[64,64]),activation_fn=torch.nn.Tanh,optimizer_kwargs=dict(eps=1e-5))
    cls = sb.PPO if stock else Learner
    model = cls("MlpPolicy",env,seed=seed,policy_kwargs=net,**SETTINGS)
    assert all(getattr(model,k)==v for k,v in SETTINGS.items() if k not in ("device","clip_range"))
    assert model.n_envs==LANES and model.device.type=="cpu" and model.clip_range(.5)==.16
    assert model.policy.optimizer.defaults["eps"]==1.e-5 and not model.policy.squash_output
    state = model.policy.state_dict()
    state.update(r.weights(start))
    model.policy.load_state_dict(state,strict=True)
    assert signature(model)["actor"]==tensors_digest(r.weights(start).values())
    model.history = []
    model.method = method
    return model,env


def run(job):
    dest,start,method,seed,updates,stock = job
    path = dest/f"{start}-{method}-{seed}"
    path.mkdir(parents=True,exist_ok=False)
    begin,cpu = monotonic(),process_time()
    guide = tensors_digest(r.weights("early").values())
    model,env = build(start,method,seed,stock)
    before = signature(model)
    rng = sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
    model.learn(updates*SIZE)
    after = signature(model)
    assert after["optimizer_steps"] == 24*updates and model._n_updates==6*updates
    assert model.num_timesteps==updates*SIZE and all(e.commands==updates*256 for e in env.envs)
    assert tensors_digest(r.weights("early").values())==guide
    if start=="early" and method=="copy":
        assert before["actor"]==after["actor"]
    if not stock:
        assert len(model.history)==updates
        save(path/"training.csv",model.history)
    final = model.policy.state_dict()
    with (path/"student.npz").open("xb") as f:
        np.savez_compressed(f,**{k:final[k].numpy() for k in r.ACTOR})
    proof = dict(seed=seed,init=start,method=method,stock=stock,guide=guide,before=before,after=after,rng=rng,
                 setup=SETTINGS,coeff=MULTIPLIER[method],torch=torch.__version__,numpy=np.__version__,
                 sb3=sb.__version__,mujoco=mujoco.__version__,sources=sources(),steps=updates*SIZE,
                 guides=0 if stock else updates*24*512,starts=[e.episodes for e in env.envs],
                 log=None if stock else sha(path/"training.csv"),actor=sha(path/"student.npz"),
                 cpu=process_time()-cpu,seconds=monotonic()-begin)
    (path/"receipt.json").write_text(json.dumps(proof,indent=2)+"\n")
    env.close()
    return proof


def parity(dest):
    items = []
    for name in ("plain","reference"):
        item = run((dest/name,"late","ppo",SEED,2,name=="reference"))
        items.append(item)
    for k in ("guide","before","after","rng","steps","starts"):
        assert items[0][k]==items[1][k],k
    third = run((dest/"zero","early","copy",SEED,2,False))
    for i in (items[0],third):
        assert items[1]["before"]["critic"]==i["before"]["critic"]
    record = dict(proofs=items,zero=third)
    (dest/"parity.json").write_text(json.dumps(record,indent=2)+"\n")
    print("Two complete PPO updates match stock. Copy of own initial law is stationary.")


def fit(dest,workers):
    dest.mkdir(parents=True,exist_ok=False)
    jobs = [(dest,start,method,SEED,ROUNDS,False) for start in r.NAMES for method in METHODS]
    with get_context("fork").Pool(workers) as pool:
        for record in pool.imap(run,jobs):
            print(record["init"],record["method"],record["steps"],round(record["seconds"],2),flush=True)


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("dest",type=Path)
    p.add_argument("--parity",action="store_true")
    p.add_argument("--workers",type=int,default=2)
    a = p.parse_args()
    if a.parity:
        parity(a.dest)
    else:
        fit(a.dest,a.workers)
