"""Controlled Cat continuation with substep-based upright credit and subsequent resets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from math import cos
from statistics import fmean
import subprocess
from time import monotonic, time

import mujoco as mj
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from actors import actor
from archive_store import artifacts
from athlete_audit.benchmark import ROOT, contestant
from athlete_audit.cat_falls import FloorReader, PRIMARY_LOAD_FRACTION, running, states, TRUNK, INVERTED
from refinement.evaluation import check_physics, records
from refinement.hurdles import packet
from tier1.common import GRID, of_state, safe_write, save, sha, stamp, write_csv
from tier1.lane import Lane, rng, schedule
from tier1.train import settings

PARENTS = ("cat-running 67112-T6", "cat-running 67129-T6")
SEEDS = (193411, 193412)
ARMS = ("raw", "credit", "credit-fall")
CALIBRATION = range(98541000, 98541004)
DEV = range(98541100, 98541112)
TEST = range(98541200, 98541224)
EVENTS = ("earth", "to_moon", "to_ice", "to_leg", "moon_ice", "ice_moon")
AGES = (0, 128, 256, 512, 768)
STRIDE = 2400


@lru_cache(maxsize=18)
def earlier_tape(body,seed,window):
    """Change just the onset draw in the same paired T6 school."""
    from tier1.common import HZ
    hz=HZ[body]
    start=rng(seed,window,0).permutation([0,0,0,1,2,3])
    tape=np.tile(start,(20*hz,1)).astype(np.int8)
    other=rng(seed,window,21).permutation(np.flatnonzero(start))
    times=rng(seed,window,22).choice(GRID[:3],3)
    for i,j,a in zip(np.flatnonzero(start==0),other,times):
        tape[a*hz:(a+7)*hz,i]=start[j]
        tape[a*hz:(a+7)*hz,j]=0
    tape.setflags(write=False)
    return tape


class FallAwareLane(Lane):
    def __init__(self, arm, seed_id=0, lane=0, *, timing="school"):
        super().__init__("cat", "T6", seed_id, lane)
        self.rule = arm
        self.timing = timing
        self.reader = FloorReader(self.model)
        self.required = round(.10/self.model.opt.timestep)
        self.reward_suppressed = 0.
        self.confirmations = 0

    def _new_window(self):
        super()._new_window()
        if self.timing == "early":
            self.tape = earlier_tape(self.body,self.seed_id,self.window)[:,self.lane]

    def reset(self, **kw):
        self.streak = 0
        self.confirmed = False
        return super().reset(**kw)

    def integrate(self):
        self.suppressed = 0.
        m, d = self.model, self.data
        for _ in range(self.skip):
            before, pitch = float(d.qpos[0]), float(d.qpos[2])
            mj.mj_step(m, d)
            self.reader.sample(d, before, pitch)
            _, after, _, foot, limb, trunk = self.reader.rows.pop()
            bad = trunk >= PRIMARY_LOAD_FRACTION or (cos(pitch)<0 and foot+limb+trunk >= PRIMARY_LOAD_FRACTION)
            self.streak = self.streak+1 if bad else 0
            if self.streak == self.required and not self.confirmed:
                self.confirmations += 1
                self.confirmed = True
            if bad or (self.rule=="credit-fall" and self.confirmed):
                self.suppressed += max(0., after-before)

    def step(self, u):
        obs, reward, end, truncated, info = super().step(u)
        if self.rule != "raw":
            reward -= self.suppressed
            self.reward_suppressed += self.suppressed
        if self.rule == "credit-fall" and self.confirmed:
            self.fallen = True
            if self.training:
                self.falls += 1
                self.first_fall = min(self.first_fall, self.t)
                if self.t == self.n:
                    self.last = (self.initial, self.tape, self.counts, self.falls, self.first_fall)
        return obs, reward, end or self.fallen, truncated, info


def calibrate(record, *, weak=False):
    act = (lambda obs: np.full(6,.85,dtype="f")) if weak else contestant(record)
    saved=[]
    for key in CALIBRATION:
        for event in ("earth","moon","moon_ice"):
            ref, audit, samples = running(record,act,key,event)
            flagged = states(samples,PRIMARY_LOAD_FRACTION)
            expected = sum(max(0.,row[1]-row[0]) for row,category in zip(samples,flagged)
                           if category in (TRUNK,INVERTED))
            rows = []
            for rule in ARMS:
                env = FallAwareLane(rule)
                tape,_,_ = schedule("cat",key,event)
                obs,_ = env.reset(options=dict(key=key,tape=tape))
                start = sha256(env.initial.tobytes()).hexdigest()
                points = [0.]
                while True:
                    obs,_,end,_,_ = env.step(act(obs))
                    points.append(env.x)
                    if end:
                        break
                trace=sha256(np.array(points).tobytes()).hexdigest()
                onset=audit["primary"]["confirmed_s"]
                assert start==ref["start"]
                if rule!="credit-fall" or onset is None:
                    assert trace==ref["trace"]
                if rule=="credit":
                    np.testing.assert_allclose(env.reward_suppressed,expected,atol=1e-9,rtol=0)
                if rule=="credit-fall" and onset is not None:
                    assert env.fallen and -1e-10 <= env.t/env.hz-onset <= 1/env.hz+1e-10, (key,event,env.t,onset,env.fallen)
                rows.append(dict(rule=rule,commands=env.t,suppressed=env.reward_suppressed,
                                 failures=env.confirmations,start=start,trace=trace))
                env.close()
            saved.append(dict(key=key,event=event,offline=audit,online=rows))
    if weak:
        assert any(r["offline"]["primary"]["onset_s"] is not None for r in saved), "negative control must load trunk or inverted support"
    return saved


class Cutoff(Exception):
    pass


def fit(job):
    out,name,record,seed,arm,cutoff=job[:6]
    timing=job[6] if len(job)>6 else "school"
    path=out/name
    path.mkdir()
    origin=dict(parent=record,seed=seed,arm=arm,timing=timing)
    save(path/"origin.json",origin)
    begin=monotonic()
    cpu=0.
    history=[]
    exposure=np.zeros(4,np.int64)
    vec=DummyVecEnv([lambda i=i: FallAwareLane(arm,seed,i,timing=timing) for i in range(6)])

    class Student(PPO):
        def train(self):
            nonlocal cpu
            started=monotonic()
            super().train()
            cpu+=monotonic()-started
            age=self.num_timesteps//STRIDE
            exposure[:]+=sum((e.last[2] for e in vec.envs),start=np.zeros(4,np.int64))
            assert exposure.sum()==self.num_timesteps
            history.append(dict(age=age,seconds=monotonic()-begin,optimizer_s=cpu,
                                reward=float(self.rollout_buffer.rewards.mean()),
                                std=float(self.policy.log_std.exp().mean().detach()),
                                clip=float(self.logger.name_to_value["train/clip_fraction"])))
            stop=time()>=cutoff
            if age in AGES or stop:
                persist(self,age)
            if stop and age < AGES[-1]:
                raise Cutoff

    def persist(m,age):
        target=path/f"age-{age:03}"
        target.mkdir()
        safe_write(target/"policy.pt",lambda file:torch.save(m.policy.state_dict(),file))
        if age:
            safe_write(target/"recovery.pt",lambda file:torch.save(packet(m),file))
        save(target/"complete.json",dict(age=age,exposure=exposure.tolist(),sha256=sha(target/"policy.pt"),
                    init=of_state(m.policy.state_dict()) if not age else None,
                    state_sha256=sha(target/"recovery.pt") if age else None,
                    seconds=monotonic()-begin,substep_falls=sum(e.confirmations for e in vec.envs),
                    suppressed=sum(e.reward_suppressed for e in vec.envs),optimizer_s=cpu))
        print(stamp(),name,age,monotonic()-begin,flush=True)

    m=Student("MlpPolicy",vec,learning_rate=.00003,**settings("cat",seed),
              policy_kwargs=dict(net_arch=dict(pi=[64,64],vf=[64,64]),activation_fn=torch.nn.Tanh,
                                 optimizer_kwargs=dict(eps=1e-5)))
    source=ROOT/record["path"]
    assert sha(source)==record["checksum"]
    weights=torch.load(source,weights_only=True)
    m.policy.load_state_dict(weights,strict=True)
    with torch.no_grad():
        m.policy.value_net.weight.zero_()
        m.policy.value_net.bias.zero_()
    try:
        persist(m,0)
        try:
            m.learn(AGES[-1]*STRIDE,log_interval=None)
        except Cutoff:
            pass
        age=m.num_timesteps//STRIDE
        save(path/"updates.json",history)
        result=dict(name=name,seed=seed,arm=arm,age=age,commands=m.num_timesteps,seconds=monotonic()-begin,
                    optimizer_s=cpu,exposure=exposure.tolist())
        save(path/"done.json",result)
        return result
    finally:
        vec.close()


def score(job):
    rec, path, name, age, keys = job
    began = monotonic()
    act = actor(path)
    rows = []
    for event in EVENTS:
        for key in keys:
            raw, grade, _ = running(rec,act,key,event)
            primary = grade["primary"]
            rows.append(dict(key=key,event=event,commands=grade["ticks"]//5,**raw,
                             corrected=primary["metres"],fall=primary["onset_s"] is not None,
                             onset=primary["onset_s"],support=grade["fall_onset_kind"],
                             jumps=grade["jumps"],inverted_m=grade["inverted_supported_m"]))
    return dict(name=name,age=age,rows=rows,sha256=sha(path),seconds=monotonic()-began)


def main(workers,cutoff):
    out=artifacts("overnight-cat-v3",expected=1<<29)
    out.mkdir()
    began=monotonic()
    parents=records(PARENTS)
    jobs=[(out,f"{seed}-{arm}",parents[parent],seed,arm,cutoff)
          for seed,parent in zip(SEEDS,PARENTS) for arm in ARMS]
    save(out/"registration.json",dict(parents=parents,seeds=SEEDS,arms=ARMS,ages=AGES,
         settings=settings("cat",SEEDS[0]),learning_rate=.00003,load=.10,dwell=.10,
         cal=list(CALIBRATION),dev=list(DEV),independent=list(TEST),events=EVENTS,
         decision="fixed matched endpoint; each seed starts from a separate historical T6 career",
         started=stamp(),code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()))
    save(out/"preflight.json",dict(competent=calibrate(parents[PARENTS[0]]),
                                    constant_command_negative_control=calibrate(parents[PARENTS[0]],weak=True)))
    with ProcessPoolExecutor(workers) as pool:
        fit_results=list(pool.map(fit,jobs))
        ages=[a for a in AGES if all((out/n/f"age-{a:03}/complete.json").is_file() for _,n,*_ in jobs)]
        for seed in SEEDS:
            arms=[r for r in fit_results if r["seed"]==seed and r["age"]==ages[-1]]
            exposures={tuple(r["exposure"]) for r in arms}
            assert len(exposures)<=1
        save(out/"sealed-tests.json",dict(age=ages[-1],keys=list(TEST)))
        for split,keys,grid in (("dev",DEV,ages),("test",TEST,ages[-1:])):
            traits=[(rec,out/name/f"age-{a:03}/policy.pt",name,a,keys)
                    for _,name,rec,*_ in jobs for a in grid]
            traits += [(rec,ROOT/rec["path"],name,None,keys) for name,rec in parents.items()]
            raw=list(pool.map(score,traits))
            check_physics(raw)
            save(out/f"{split}.json",raw)
            tab=[]
            for item in raw:
                for event in EVENTS:
                    rows=[r for r in item["rows"] if r["event"]==event]
                    tab.append(dict(name=item["name"],age=item["age"],event=event,n=len(rows),
                        finishes=sum(not r["fall"] for r in rows),corrected=fmean(r["corrected"] for r in rows),
                        raw=fmean(r["metres"] for r in rows),body_falls=sum(r["support"]=="trunk_support" for r in rows),
                        inverted_falls=sum(r["support"]=="inverted_support" for r in rows),
                        inverted_metres=fmean(r["inverted_m"] for r in rows),
                        commands=sum(r["commands"] for r in rows),sha256=item["sha256"]))
            write_csv(out/f"{split}.csv",tab)
    save(out/"complete.json",dict(results=fit_results,ages=ages,seconds=monotonic()-began,finished=stamp()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--cutoff",type=float,required=True)
    a=p.parse_args()
    main(a.workers,a.cutoff)
