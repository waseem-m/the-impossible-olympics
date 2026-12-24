"""Test whether the observed pace gains persist after more matched practice."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from statistics import fmean
import subprocess
from time import monotonic, time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from archive_store import artifacts
from overnight.pace import FROZEN, PaceLane, SEEDS, score
from refinement.evaluation import records
from tier1.common import read,safe_write,save,sha,stamp,store_state,write_csv
from tier1.train import restore,settings,snapshot
from tier1_improvement.earth_extensions import equal

GRID=(1000,1250,1500,1750,2000)
REPLAY=750
DEV=range(98582100,98582112)
TEST=range(98582200,98582248)


class EndFit(Exception):
    pass


def fit(job):
    src,out,spec,cutoff=job
    seed,variant=spec["seed"],spec["variant"]
    name=f"{seed}-{variant}"
    prior=src/name
    path=out/name
    path.mkdir()
    save(path/"origin.json",spec)
    started=monotonic()
    age0=REPLAY
    exposure=np.zeros(4,dtype=np.int64)
    trajectory=[]
    measuring_replay=True
    inner_seconds=0.

    def packet(age):
        p=prior/f"age-{age:03}"
        digest=sha(p/"resume.pt")
        assert digest==read(p/"complete.json")["resume"]
        return torch.load(p/"resume.pt",weights_only=True),digest

    source,source_sha=packet(age0)
    comparator,comparator_sha=packet(GRID[0])

    def env(i):
        lane=PaceLane(spec["record"],spec["parent"],seed,i,arm=variant,measure=True,scales=spec["scales"])
        lane.window=source["window"]-1
        return lane

    vec=DummyVecEnv([lambda i=i: env(i) for i in range(6)])

    class Student(PPO):
        def train(self):
            nonlocal inner_seconds
            t=monotonic()
            super().train()
            inner_seconds+=monotonic()-t
            age=self.num_timesteps//3000
            trajectory.append(dict(age=age,seconds=monotonic()-started,optimizer_s=inner_seconds,
                              reward=float(self.rollout_buffer.rewards.mean()),
                              clip=float(self.logger.name_to_value["train/clip_fraction"])))
            if measuring_replay:
                return
            cut=time()>=cutoff and age%5==0
            if age in GRID or cut:
                persist(age)
            if cut and age<GRID[-1]:
                raise EndFit

    def persist(age):
        target=path/f"age-{age:03}"
        target.mkdir()
        digest=store_state(target/"policy.pt",m.policy.state_dict())
        carry=snapshot(m,age)
        carry.update(window=age//5,last_disturbance=[e.last_disturbance for e in vec.envs])
        safe_write(target/"resume.pt",lambda f:torch.save(carry,f))
        save(target/"complete.json",dict(age=age,sha256=digest,resume=sha(target/"resume.pt"),
                          exposure=(exposure+sum(e.exposure for e in vec.envs)).tolist(),
                          seconds=monotonic()-started))
        print(stamp(),name,age,monotonic()-started,flush=True)

    opts=dict(settings("biped",seed),gamma=.998)
    m=Student("MlpPolicy",vec,learning_rate=.00003,**opts,
             policy_kwargs=dict(net_arch=dict(pi=[32,32],vf=[32,32]),activation_fn=torch.nn.Tanh,
                                log_std_init=float(np.log(.08)),optimizer_kwargs=dict(eps=1e-5)))
    m.origin=spec
    restore(m,source)
    try:
        m.learn((GRID[0]-age0)*3000,log_interval=None,reset_num_timesteps=False)
        measured=snapshot(m,GRID[0])
        for key in ("policy","optimizer","updates","step","torch_rng","numpy_rng","origin"):
            assert equal(measured[key],comparator[key]),(name,key)
        assert all(e.window==GRID[0]//5 and e.t==0 for e in vec.envs)
        replay_elapsed=monotonic()-started
        replay_optimizer=inner_seconds
        prior_start=np.array(read(prior/f"age-{age0:03}/complete.json")["exposure"])
        expected=np.array(read(prior/f"age-{GRID[0]:03}/complete.json")["exposure"])
        np.testing.assert_array_equal(expected,prior_start+sum(e.exposure for e in vec.envs))
        exposure[:]=prior_start
        save(path/"resume-validation.json",dict(source=source_sha,target=comparator_sha,commands=(GRID[0]-age0)*3000,
                                               seconds=replay_elapsed,exact=True))
        print(stamp(),name,"pace replay exact",replay_elapsed,flush=True)
        measuring_replay=False
        persist(GRID[0])
        try:
            m.learn((GRID[-1]-GRID[0])*3000,log_interval=None,reset_num_timesteps=False)
        except EndFit:
            pass
        age=m.num_timesteps//3000
        save(path/"updates.json",trajectory)
        done=dict(name=name,age=age,new_commands=(age-GRID[0])*3000,
                  complete=age==GRID[-1],verification_commands=(GRID[0]-age0)*3000,
                  seconds=monotonic()-started,verification_seconds=replay_elapsed,
                  optimizer_seconds=inner_seconds-replay_optimizer)
        save(path/"done.json",done)
        return done
    finally:
        vec.close()


def compare(out,registry,fits,specs,pool):
    clock=monotonic()
    ages=[a for a in GRID if all((out/f"{f['name']}/age-{a:03}/complete.json").is_file() for f in fits)]
    save(out/"sealed-tests.json",dict(endpoint=ages[-1],keys=list(TEST)))
    for split,keys,grid in (("development",DEV,ages),("independent",TEST,ages[-1:])):
        jobs=[]
        for spec in specs:
            for age in grid:
                s,v=spec["seed"],spec["variant"]
                jobs.append((spec["record"],str(s),v,age,out/f"{s}-{v}/age-{age:03}/policy.pt",keys))
        jobs.extend((r,n,"frozen",None,None,keys) for n,r in registry.items())
        raw=list(pool.map(score,jobs))
        save(out/f"{split}.json",raw)
        rows=[]
        observed={}
        for r in raw:
            b=r["rows"]
            for x in b:
                assert observed.setdefault(x["key"],x["start"])==x["start"]
            rows.append(dict(name=r["name"],variant=r["variant"],age=r["age"],n=len(b),
                finishes=sum(x["survive"] for x in b),metres=fmean(x["metres"] for x in b),
                seconds=fmean(x["time"] for x in b),early_metres=fmean(x["d2"] for x in b),
                mid_mps=fmean(x["mid_speed"] for x in b),late_mps=fmean(x["late_speed"] for x in b),
                work=fmean(x["work"] for x in b),loaded_slip=fmean(x["loaded_slip"] for x in b),
                commands=sum(x["commands"] for x in b),checkpoint=r["checkpoint"],scorer_worker_s=r["seconds"]))
        write_csv(out/f"{split}.csv",rows)
    return ages,monotonic()-clock


def main(workers,cutoff):
    src=artifacts("overnight-pace")
    out=artifacts("overnight-pace-long-v2",expected=512<<20)
    out.mkdir()
    began=monotonic()
    reg=read(src/"registration.json")
    specs=[dict(s,scales=tuple(s["scales"])) for s in reg["jobs"]]
    with (src/"development.csv").open(newline="") as f:
        selected=list(csv.DictReader(f))
    tail=[dict(seed=s,variant=v,observations=[(r["age"],r["finishes"],r["metres"]) for r in selected
             if r["name"]==str(s) and r["variant"]==v and r["age"] in ("500","750","1000")])
          for s in SEEDS for v in ("direct","target")]
    save(out/"registration.json",dict(jobs=specs,ages=GRID,earlier=sha(src/"registration.json"),
          tail=tail,reason="Two target-reward seeds had sustained pace gains; one direct career was faster at 750 then regressed",
          validation="Repeat the original 750→1000 block against exact archive weights, Adam, RNG and scheduled exposure",
          lr=.00003,development=list(DEV),independent=list(TEST),started=stamp(),
          code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()))
    with ProcessPoolExecutor(workers) as pool:
        fits=list(pool.map(fit,[(src,out,s,cutoff) for s in specs]))
        ages,scoring=compare(out,records(FROZEN),fits,specs,pool)
    save(out/"complete.json",dict(fits=fits,common=ages,seconds=monotonic()-began,
                                   scoring_wall_seconds=scoring,finished=stamp()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--cutoff",type=float,required=True)
    a=p.parse_args()
    main(a.workers,a.cutoff)
