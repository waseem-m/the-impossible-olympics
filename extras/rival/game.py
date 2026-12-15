"""The rival can wait or make one binding announcement. Runner weights never change."""
import argparse
from dataclasses import dataclass
import csv
from functools import lru_cache
import json
from multiprocessing import get_context
from time import monotonic

import gymnasium as gym
import numpy as np
import stable_baselines3 as sb
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from rival.collect import check
from rival.track import BASE,OUT,SPLIT,TIMES,COUNT,REGULAR,sha,entrant,WALK_XML

SEEDS = tuple(range(7101,7113))
RATES = (.0003,.001)
MODES = ("state","clock")
WIDTH = COUNT-1+7
BATCH,STEPS,UPDATES = 32,64,80
torch.set_num_threads(1)


@dataclass
class Bank:
    keys: np.ndarray
    outcomes: np.ndarray
    sensors: np.ndarray
    proof: np.ndarray

    def __post_init__(self):
        assert len(self.keys)==len(self.outcomes)==len(self.sensors)==len(self.proof)
        for r,z,d in zip(self.outcomes,self.sensors,self.proof):
            check((r,z,d))
        self.active = self.outcomes[:,:,8].astype(bool)

    def observe(self,i,j,mode):
        x = np.zeros(WIDTH,np.float32)
        if j<COUNT-1 and self.active[i,j]:
            x[j] = 1.
            if mode=="state":
                x[-7:] = self.sensors[i,j]
        return x


@lru_cache(None)
def load(name,split):
    with np.load(OUT/f"{name}-{split}.npz") as f:
        assert f["runner"]==entrant(name)["sha256"] and f["body"]==sha(WALK_XML)
        assert np.array_equal(f["keys"],SPLIT[split]) and np.array_equal(f["times"],TIMES)
        return Bank(f["keys"],f["result"],f["sensors"],f["proof"])


class Timing(gym.Env):
    def __init__(self,bank,mode):
        if mode not in MODES:
            raise ValueError("Choose state or clock")
        self.bank,self.mode = bank,mode
        self.action_space = gym.spaces.Discrete(2)
        self.observation_space = gym.spaces.Box(-np.inf,np.inf,(WIDTH,),np.float32)
        self.episodes = 0
        self.choices = np.zeros(COUNT,int)
        self.done = True

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        self.j = 0
        self.i = int(self.np_random.integers(len(self.bank.keys))) if options is None else options["index"]
        self.done = False
        return self.bank.observe(self.i,self.j,self.mode),{}

    def step(self,action):
        if self.done or action not in (0,1):
            raise ValueError("Expected a valid decision in a live race")
        i,j = self.i,self.j
        if not self.bank.active[i,j]:
            choice = COUNT-1
        elif action:
            choice = j
        elif j==COUNT-2 or not self.bank.active[i,j+1]:
            choice = COUNT-1
        else:
            self.j += 1
            return self.bank.observe(i,j+1,self.mode),0.,False,False,{}
        x = self.bank.outcomes[i,choice,0]
        self.done = True
        self.episodes += 1
        self.choices[choice] += 1
        return np.zeros(WIDTH,np.float32),-float(x)/20,True,False,dict(time_index=choice)


class StopRule(torch.nn.Module):
    def __init__(self,state):
        super().__init__()
        self.model = torch.nn.Sequential(torch.nn.Linear(WIDTH,32),torch.nn.Tanh(),
            torch.nn.Linear(32,32),torch.nn.Tanh(),torch.nn.Linear(32,2))
        for index,name in ((0,"mlp_extractor.policy_net.0"),(2,"mlp_extractor.policy_net.2"),(4,"action_net")):
            self.model[index].load_state_dict({k:state[name+"."+k] for k in ("weight","bias")})
        self.eval()

    @torch.no_grad()
    def __call__(self,values):
        x = torch.from_numpy(np.asarray(values,dtype=np.float32))
        logits = self.model(x)
        assert torch.isfinite(logits).all()
        return logits.argmax(-1).numpy()


def assign(bank,mode,rule):
    # Only the currently alive, uncommitted subset enters the actor at each step.
    n = len(bank.keys)
    result = np.full(n,COUNT-1,dtype=int)
    for j in range(COUNT-1):
        live = np.flatnonzero(bank.active[:,j]&(result==COUNT-1))
        if not len(live):
            break
        values = np.zeros((len(live),WIDTH),np.float32)
        values[:,j] = 1.
        if mode=="state":
            values[:,-7:] = bank.sensors[live,j]
        actions = rule(values)
        result[live[actions==1]] = j
    return result


def point(bank,actions):
    return bank.outcomes[np.arange(len(bank.keys)),actions]


def label(mode,rate,seed):
    return f"{mode}-{round(rate*10000)}-{seed}"


def fit(job):
    folder,mode,rate,seed,tiny = job
    train = load("leg","smoke" if tiny else "school")
    tune = load("leg","smoke" if tiny else "practice")
    run = OUT/folder/label(mode,rate,seed)
    run.mkdir(parents=True)
    lanes = DummyVecEnv([lambda:Timing(train,mode) for _ in range(BATCH)])
    net = dict(net_arch=dict(pi=[32,32],vf=[32,32]),activation_fn=torch.nn.Tanh,
               optimizer_kwargs={"eps":1e-5})
    cfg = dict(n_steps=STEPS,batch_size=256,n_epochs=6,learning_rate=rate,gamma=1.,
               gae_lambda=1.,clip_range=.2,normalize_advantage=True,ent_coef=.005,vf_coef=.5,
               max_grad_norm=.5,seed=seed,device="cpu",use_sde=False)
    total = 2 if tiny else UPDATES
    started = monotonic()
    class Logged(sb.PPO):
        def train(self):
            assert np.isfinite(self.rollout_buffer.returns).all()
            super().train()
            i = self.num_timesteps//(STEPS*BATCH)
            assert self._n_updates==i*cfg["n_epochs"]
            measures = [self.logger.name_to_value["train/"+s] for s in metric]
            assert np.isfinite(measures).all()
            counts = sum(e.choices for e in lanes.envs)
            log.writerow([i,self.num_timesteps,round(monotonic()-started,3),int(counts.sum()),
                          *measures,*counts])
            if i%10==0:
                file.flush()
    model = Logged("MlpPolicy",lanes,policy_kwargs=net,**cfg)
    for k,v in cfg.items():
        if k not in ("clip_range","learning_rate","device"):
            assert getattr(model,k)==v
    assert model.n_envs==32 and model.clip_range(1.)==.2 and model.target_kl is None
    assert model.lr_schedule(0.)==rate and model.clip_range_vf is None
    with torch.no_grad():
        model.policy.action_net.bias[1] = -2.75
    torch.save(model.policy.state_dict(),run/"initial.pt")
    metric = "approx_kl clip_fraction entropy_loss value_loss policy_gradient_loss".split()
    with (run/"progress.csv").open("x") as file:
        log = csv.writer(file,lineterminator="\n")
        log.writerow(["update","decisions","seconds","races",*metric,*map(str,TIMES)])
        model.learn(total*STEPS*BATCH)
    assert model.num_timesteps==total*BATCH*STEPS
    torch.save(model.policy.state_dict(),run/"final.pt")
    # Validate the exact deterministic action sequence by replaying the gym environment.
    rule = StopRule(model.policy.state_dict())
    selected = assign(tune,mode,rule)
    sim = Timing(tune,mode)
    for i in range(min(20,len(tune.keys))):
        obs,_ = sim.reset(options=dict(index=i))
        while not sim.done:
            a = int(model.predict(obs,deterministic=True)[0])
            assert a==int(rule(obs))
            obs,reward,_,_,info = sim.step(a)
        assert info["time_index"]==selected[i] and reward==-float(tune.outcomes[i,selected[i],0])/20
    count = sum(e.episodes for e in lanes.envs)
    lanes.close()
    metadata = dict(mode=mode,rate=rate,seed=seed,tiny=tiny,settings=cfg,decisions=model.num_timesteps,
                    initial=sha(run/"initial.pt"),final=sha(run/"final.pt"),sb3=sb.__version__,
                    torch=torch.__version__,source=sha(BASE/"game.py"),seconds=round(monotonic()-started,3),
                    model=str(model.policy),races=count,practice=point(tune,selected)[:,0].mean())
    with (run/"complete.json").open("x") as f:
        json.dump(metadata,f,indent=2)
    return run.name,count,round(metadata["practice"],4),metadata["seconds"]


def launch(tiny,folder,workers):
    jobs = [(folder,m,r,s,tiny) for s in (SEEDS[:1] if tiny else SEEDS) for m in MODES for r in RATES]
    active = []
    for job in jobs:
        d,m,r,s,smoke = job
        dest = OUT/d/label(m,r,s)
        if (dest/"complete.json").is_file():
            row = json.loads((dest/"complete.json").read_text())
            assert row["source"]==sha(BASE/"game.py") and row["tiny"]==smoke
        elif dest.exists():
            raise RuntimeError(f"Archive interrupted work before restarting {dest.name}")
        else:
            active.append(job)
    with get_context("fork").Pool(workers) as p:
        for row in p.imap_unordered(fit,active):
            print(*row,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("--tiny",action="store_true")
    p.add_argument("--workers",type=int,default=4)
    a = p.parse_args()
    launch(a.tiny,a.folder,a.workers)
