"""On-policy continuations. Each arm changes only the objective for a given seed."""
import csv
import json
from multiprocessing import get_context
from time import monotonic
import argparse
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from sprint80.race import HOME, ROOT, Lane, layout, score, sha, FAMILIES, BANK

POOL = ("seven","varied","pace","gauge")
ARMS = ("native","safe","middle","fast","sparse","win")


def opposition(path):
    rows = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            assert r["read"]=="true" and r["old"]=="0"
            key = (int(r["key"]),r["family"])
            a = rows.setdefault(key,{})
            assert r["name"] not in a
            a[r["name"]] = int(r["time"]) if r["time"] else None
    assert set(rows)=={(k,b) for k in range(251000,251096) for b in FAMILIES}
    assert all(set(v)==set(POOL) for v in rows.values())
    return {k:tuple(v[n] for n in POOL) for k,v in sorted(rows.items())}


class RaceTraining(gym.Env):
    def __init__(self,arm,blind,table,seed,writer):
        self.lane = Lane()
        self.observation_space = self.lane.observation_space
        self.action_space = self.lane.action_space
        self.arm,self.blind = arm,blind
        self.table = table
        self.writer = writer
        self.draw = np.random.default_rng(seed)
        self.queue = []

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        if not self.queue:
            self.queue = list(self.table)
            self.draw.shuffle(self.queue)
        self.index = self.queue.pop()
        key,family = self.index
        obs = self.lane.start(key,layout(key,family),[40]*7 if self.blind else None)
        return obs,{}

    def step(self,action):
        obs,native,_,_,_ = self.lane.step(action)
        reward = native if self.arm=="native" else 0.
        if not self.lane.stop:
            return obs,reward,False,False,{}
        r = self.lane.verdict()
        if self.arm!="native":
            reward = score(self.arm,r,self.table[self.index])
        self.writer.writerow([*self.index,r["reason"],r["jumps"],r["time"],self.lane.t,
                              score("win",r,self.table[self.index])])
        return obs,reward,True,False,{}


def train(args):
    batch,arm,blind,seed,lr,std,rounds,neutral = args
    torch.set_num_threads(1)
    start = monotonic()
    out = ROOT/batch/f"{arm}-{'range' if blind else 'true'}-{seed}"
    out.mkdir(parents=True)
    pool = ROOT/"pool.csv"
    master = HOME/"weights/vault.pt"
    assert sha(master)==BANK["vault"]["sha"]
    with (out/"episodes.csv").open("x") as eps, (out/"progress.csv").open("x") as prog:
        w = csv.writer(eps)
        w.writerow("key,family,reason,jumps,time,steps,win".split(","))
        env = RaceTraining(arm,blind,opposition(pool),seed,w)
        vec = DummyVecEnv([lambda:env])
        log = csv.writer(prog)
        metrics = ("value_loss","policy_gradient_loss","approx_kl","clip_fraction","std")
        log.writerow(["update","steps","elapsed",*metrics])
        class Audit(PPO):
            def train(self):
                super().train()
                i = self.num_timesteps//self.n_steps
                values = [self.logger.name_to_value["train/"+m] for m in metrics]
                assert np.isfinite(values).all()
                log.writerow([i,self.num_timesteps,monotonic()-start,*values])
                if i in (rounds//2,rounds):
                    torch.save(self.policy.state_dict(),out/f"{i}.pt")
                eps.flush()
                prog.flush()
        settings = dict(n_steps=1024,batch_size=256,n_epochs=4,gamma=1.,gae_lambda=1.,
                        learning_rate=lr,clip_range=.18,normalize_advantage=True,
                        max_grad_norm=.5,ent_coef=0.,vf_coef=.5,seed=seed,device="cpu")
        model = Audit("MlpPolicy",vec,**settings)
        weights = torch.load(master,weights_only=True,map_location="cpu")
        # Do not import a value function fitted to another reward.
        actor = {k:v for k,v in weights.items() if "policy_net" in k or "action_net" in k}
        state = model.policy.state_dict()
        assert len(actor)==6
        state.update(actor)
        if neutral:
            # Vault encodes 40 cm as zero on all 37 height-dependent inputs.
            # Both arms begin with identical actions, learned locomotion and range sensing.
            layer = state["mlp_extractor.policy_net.0.weight"]
            assert layer.shape==(64,73)
            layer[:,36:]=0
            state["mlp_extractor.value_net.0.weight"][:,36:]=0
        state["log_std"].fill_(np.log(std))
        state["value_net.weight"].zero_()
        state["value_net.bias"].zero_()
        model.policy.load_state_dict(state)
        assert model.gamma==model.gae_lambda==1 and model.n_envs==1 and not model.use_sde
        (out/"settings.json").write_text(json.dumps(dict(settings=settings,arm=arm,
            blind=blind,neutral=neutral,initial_std=std,rounds=rounds,parent=sha(master),panel=sha(pool),
            code={p.name:sha(p) for p in [HOME/"race.py",HOME/"learn.py"]}),indent=2))
        model.learn(rounds*1024)
        assert model.num_timesteps==rounds*1024
        vec.close()
    return out.name, round(monotonic()-start,2)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("batch")
    p.add_argument("--arms",nargs="+",default=ARMS,choices=ARMS)
    p.add_argument("--seeds",nargs="+",type=int,default=[611,612])
    p.add_argument("--neutral",action="store_true")
    p.add_argument("--paired",action="store_true")
    p.add_argument("--lr",type=float,default=1e-5)
    p.add_argument("--std",type=float,default=.014)
    p.add_argument("--rounds",type=int,default=32)
    p.add_argument("--workers",type=int,default=12)
    a=p.parse_args()
    jobs=[(a.batch,m,b,s,a.lr,a.std,a.rounds,a.neutral) for s in a.seeds for m in a.arms
          for b in ([False,True] if a.paired else [False])]
    with get_context("fork").Pool(a.workers) as workers:
        for row in workers.imap_unordered(train,jobs):
            print(*row,flush=True)
