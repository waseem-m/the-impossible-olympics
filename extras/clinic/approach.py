"""PPO peers with no expert queries. Full terms in APPROACH.md."""
from argparse import ArgumentParser
import csv
from dataclasses import asdict
from hashlib import sha256
import json
import math
from multiprocessing import get_context
from pathlib import Path
from time import monotonic, process_time

import gymnasium as gym
import mujoco
import numpy as np
import stable_baselines3 as sb
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from academy.environment import LESSONS
from academy.projection import Students
from academy.train import SLOT, BATCH, STREAMS, sha
from academy.transfer import hash_parts
from clinic import sight, train
from clinic.train import Clinic, Recipe, PARENTS, start_model, name
from running import WALK_XML
import running

ARMS = {m+("-line" if line else ""):(m,line) for m in sight.VIEWS for line in (False,True)}
MARKS = (0,16,32)
STARTS = range(425004,425028)
OFFSET = 640000


def bonus(v,clean,arrival,contact,fall):
    return 2.8*math.exp(-.5*(v-4.14)**2)+320*clean+700*arrival-220*contact-240*fall


class Peer(Clinic):
    def __init__(self, slots, seed, lane, mode, line):
        super().__init__(slots,seed,lane,Recipe())
        self.mode,self.line_rule = mode,line
        self.record = True
        self.observation_space = gym.spaces.Box(-np.inf,np.inf,(sight.WIDTH,),np.float32)

    def vector(self, obs):
        return sight.combine(obs,self.reader.readout.obs(),self.mode)

    def begin(self,*args,**kwargs):
        initial = super().begin(*args,**kwargs)
        self.reader = sight.Senses(self)
        return self.vector(initial)

    def step(self,action):
        before = self.pass_clean
        x, r, end, cut, info = super().step(action)
        self.reader.after_step()
        if self.line_rule:
            contact = bool(self.hits)
            arrival = end and self.x>=self.line and not contact and self.pass_clean==3 and not self.fallen
            r += .06*bonus(self.data.qvel[0],self.pass_clean-before,arrival,contact,self.fallen)
            if contact:
                end,cut = True,False
        return self.vector(x),float(r),end,cut,info


def files():
    return {k:sha(p) for k,p in {"source":Path(__file__),"sensors":Path(sight.__file__),
                                    "ppo":Path(train.__file__), "specialist_map":Path(running.__file__),
                                    "xml":WALK_XML,"exam":train.HOME/"exam.py",
                                    "body":train.HOME/"environment.py"}.items()}


def fit(job):
    root, source, parent, a, marks, offset = job
    folder = root/name(source,parent,a)
    folder.mkdir(parents=True,exist_ok=False)
    started,cpu = monotonic(),process_time()
    mode,line = ARMS[a]
    seed = offset+parent
    env = DummyVecEnv([lambda i=i: Peer(marks[-1],seed,i,mode,line) for i in range(STREAMS)])
    metrics = ("approx_kl","clip_fraction","std","value_loss","policy_gradient_loss")
    class Learner(sb.PPO):
        def train(self):
            assert self.rollout_buffer.full and np.isfinite(self.rollout_buffer.returns).all()
            super().train()
            assert self._n_updates == self.num_timesteps//BATCH*7
            vals = [self.logger.name_to_value["train/"+k] for k in metrics]
            assert np.isfinite(vals).all()
            if self.num_timesteps%SLOT==0:
                slot = self.num_timesteps//SLOT
                if slot in marks:
                    torch.save(self.policy.state_dict(),folder/f"{slot}.pt")
                    print(folder.name,slot,round(monotonic()-started,1),flush=True)
                hits = sum(e.totals["contact"] for e in env.envs)
                starts = sum(e.episodes["race"] for e in env.envs)-STREAMS
                falls = sum(e.stats["falls"] for e in env.envs)
                clean = sum(e.totals["clean"] for e in env.envs)
                writer.writerow([slot,round(monotonic()-started,3),starts,hits,falls,clean,
                                 np.mean(abs(self.rollout_buffer.actions)>1),*vals])
                log.flush()

    model,settings = start_model(env,Recipe(),seed,Learner)
    with Students(seed=parent) as bank:
        file,proof = bank.source(source,128)
        sight.install(model,file,proof)
    critic = hash_parts(model.policy.state_dict(),lambda k: k not in sight.KEYS and k!="log_std")
    stream = sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
    torch.save(model.policy.state_dict(),folder/"0.pt")
    meta = dict(source=source,parent=parent,arm=a,mode=mode,line=line,marks=marks,seed=seed,
                settings=settings,recipe=asdict(Recipe()),inputs=sight.WIDTH,proof=proof,
                critic=critic,stream=stream,torch=torch.__version__,sb3=sb.__version__,
                numpy=np.__version__,mujoco=mujoco.__version__,hashes=files())
    (folder/"setup.json").write_text(json.dumps(meta,indent=2)+"\n")
    with (folder/"progress.csv").open("x") as log:
        writer = csv.writer(log,lineterminator="\n")
        writer.writerow(["slot","seconds","started","bar_hits","falls","clean_proxies","last_saturation",*metrics])
        model.learn(marks[-1]*SLOT)
    assert model.num_timesteps == marks[-1]*SLOT
    assert all(e.presented[LESSONS.index("race")]==e.counter==marks[-1]*SLOT//STREAMS for e in env.envs)
    weights = model.policy.state_dict()[sight.FIRST][:,sight.BASE:]
    assert (torch.count_nonzero(weights).item()==0) == (mode=="original")
    done = dict(steps=model.num_timesteps,updates=model.num_timesteps//BATCH,optimizer=56*model.num_timesteps//BATCH,
                cpu=process_time()-cpu,seconds=monotonic()-started,setup=sha(folder/"setup.json"),
                log=sha(folder/"progress.csv"),marks={m:sha(folder/f"{m}.pt") for m in marks})
    (folder/"complete.json").write_text(json.dumps(done,indent=2)+"\n")
    env.close()
    return folder.name,round(done["seconds"],2)


def run(root, workers, check):
    jobs = [(root,"academy",p,a,(0,1) if check else MARKS, OFFSET)
            for p in ((3303,) if check else PARENTS) for a in ARMS]
    root.mkdir(parents=True,exist_ok=False)
    with get_context("fork").Pool(workers) as pool:
        for ans in pool.imap_unordered(fit,jobs):
            print("complete",*ans,flush=True)


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("dest",type=Path)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--check",action="store_true")
    a = p.parse_args()
    run(a.dest,a.workers,a.check)
