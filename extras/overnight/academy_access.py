"""Screen replayed hurdle starts with the native 64-feature Academy policy interface."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from time import monotonic,time
import subprocess

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from actors import actor
from archive_store import artifacts
from athlete_audit.benchmark import ROOT, contestant, geometry_hash
from approach_states import state
from memory.train import model_kwargs
from overnight.hurdle_access import Practice
from refinement.evaluation import check_physics, records, summarize
from tier1.common import safe_write, save, sha, stamp, write_csv
from tier1.obstacles import PANEL, Track, card, ordinary
from tier1_improvement.fit import ACTOR

PARENTS=("memory.direct.4101@384","memory.progressive.4114@384")
SEEDS=(193711,193712)
AGES=(0,128,384,768)
STRIDE=2048
DEV=range(98571100,98571112)
TEST=range(98571200,98571224)


class AcademyTrack(Track):
    def __init__(self):
        super().__init__("biped",card("spring")["cfg"])

    def advance(self,action):
        old, x = len(self.e.hits), self.e.x
        super().advance(action)
        r = self.e.movement((self.e.x-x)*125)
        r -= 80.*(len(self.e.hits)-old)+20.*self.e.fallen+.001*float(action@action)
        self.reward = .06*r
        return self.e.obs()


class Session(Practice):
    def __init__(self,spec,lane,bank):
        super().__init__(spec,lane,bank)
        self.space=AcademyTrack()
        self.observation_space=gym.spaces.Box(-np.inf,np.inf,(64,),dtype=np.float32)

    def reset(self,**kwargs):
        super().reset(**kwargs)
        return self.space.e.obs(),{}

    def step(self,action):
        self.commands[self.mode]+=1
        self.active.append(action.copy())
        o=self.space.advance(action)
        return o,self.space.reward,bool(self.space.e.stop),False,{}


class Cutoff(Exception):
    pass


def fit(job):
    out,spec,bank,cutoff=job
    path=out/f'{spec["seed"]}-{spec["arm"]}'
    path.mkdir(exist_ok=True)
    from finish_line.data import freeze
    freeze(path/"origin.json",spec)
    started=monotonic()
    optimizer=0.
    progress=[]
    settings,net=model_kwargs(spec["seed"])
    assert settings["n_steps"]*16==STRIDE and settings["batch_size"]==256
    vec=DummyVecEnv([lambda i=i: Session(spec,i,bank) for i in range(16)])

    class Student(PPO):
        def train(self):
            nonlocal optimizer
            begin=monotonic()
            super().train()
            optimizer+=monotonic()-begin
            age=self.num_timesteps//STRIDE
            progress.append(dict(age=age,seconds=monotonic()-started,optimizer_s=optimizer,
                reward=float(self.rollout_buffer.rewards.mean()),kl=float(self.logger.name_to_value["train/approx_kl"])))
            end=time()>=cutoff
            if age in AGES or end:
                persist(age)
            if end and age<AGES[-1]:
                raise Cutoff

    def persist(age):
        target=path/f"age-{age:04}"
        if (target/"complete.json").exists():
            check_state=torch.load(target/"policy.pt",weights_only=True)
            assert all(torch.equal(v,check_state[k]) for k,v in m.policy.state_dict().items())
            return
        if target.exists():
            import uuid
            target.rename(target.with_name(target.name+"-partial-"+uuid.uuid4().hex))
        target.mkdir()
        weights=target/"policy.pt"
        safe_write(weights,lambda f:torch.save(m.policy.state_dict(),f))
        replay=target/"recovery.pt"
        if age:
            import random
            safe_write(replay,lambda f:torch.save(dict(
                actor=m.policy.state_dict(),opt=m.policy.optimizer.state_dict(),torch_rng=torch.get_rng_state(),
                numpy_rng=np.random.get_state(),python_rng=random.getstate(),state=[e.recovery() for e in vec.envs],
                decisions=m.num_timesteps,episode_starts=m._last_episode_starts,
                obs=m._last_obs,updates=m._n_updates),f))
        save(target/"complete.json",dict(age=age,checkpoint=sha(weights),resume=sha(replay) if age else None,
                                        seconds=monotonic()-started))
        print(stamp(),path.name,age,monotonic()-started,flush=True)

    m=Student("MlpPolicy",vec,**settings,policy_kwargs=net,learning_rate=.00004)
    parent=ROOT/spec["parent"]["path"]
    with np.load(parent,allow_pickle=False) as weights:
        ps=m.policy.state_dict()
        ps.update({name:torch.from_numpy(weights[f"arr_{i}"].copy()) for i,name in enumerate(ACTOR)})
        m.policy.load_state_dict(ps,strict=True)
    cand=contestant(spec["parent"])
    test=AcademyTrack()
    test.begin(98571001,ordinary("biped",98571001))
    persist(0)
    np.testing.assert_array_equal(cand(test.e.obs()),actor(path/"age-0000/policy.pt")(test.e.obs()))
    try:
        try:
            from correction.continuity import learn
            def resume_clock(elapsed,spent):
                nonlocal started,optimizer
                started-=elapsed
                optimizer=spent
            learn(m,AGES[-1]*STRIDE,path,progress,resume_clock)
        except Cutoff:
            pass
        save(path/"updates.json",progress)
        counts={k:sum(e.commands[k] for e in vec.envs) for k in vec.envs[0].commands}
        assert sum(counts.values())==m.num_timesteps and counts["whole"]*2>=m.num_timesteps
        result=dict(name=path.name,age=m.num_timesteps//STRIDE,commands=m.num_timesteps,targets=counts,
                    replay_cost=sum(e.replayed for e in vec.envs),seconds=monotonic()-started,optimizer_s=optimizer)
        save(path/"done.json",result)
        return result
    finally:
        vec.close()


def score(job):
    name,age,rec,path,keys=job
    clock=monotonic()
    predict=contestant(rec) if age is None else actor(path)
    rows=[]
    for k in keys:
        for p in PANEL:
            track=AcademyTrack()
            track.begin(k,ordinary("biped",k,p))
            physical=geometry_hash(track.e)
            while not track.e.stop:
                track.advance(predict(track.e.obs()))
            x=track.verdict()
            fail=("legal" if x["legal"] else "contact" if x["hit"] else "other_fall" if x["fall"]
                  else "timeout" if x["timeout"] else "missed_clearance")
            if fail=="other_fall" and any(d["clean"] and d["land"]>=0 and 0<=x["stop"]-d["land"]<=100 for d in track.detail):
                fail="landing_fall"
            rows.append(dict(**x,failure=fail,key=k,panel=p,physics=physical))
    return dict(name=name,age=age,rows=rows,sha256=sha(path),worker_seconds=monotonic()-clock)


def run(workers,cutoff):
    out=artifacts("overnight-academy-access",expected=768<<20)
    out.mkdir()
    clock=monotonic()
    source=artifacts("overnight-hurdle-access-v4","bank.pt")
    bank=torch.load(source,weights_only=False)
    refs=records(PARENTS)
    specs=[dict(arm=label,seed=s,parent=refs[p]) for s,p in zip(SEEDS,PARENTS) for label in ("whole","mixed")]
    save(out/"registration.json",dict(jobs=specs,ages=AGES,bank=sha(source),development=list(DEV),
         independent=list(TEST),rate=.00004,native_std=.5,settings=model_kwargs(SEEDS[0])[0],
         reason="Test external reset access in the 64-feature Academy rather than extending nominal lesson count",
         code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),started=stamp()))
    # Verify a recorded approach and a recorded landing through the native reward/sensor path.
    for m,examples in bank.items():
        for z in examples[:4]:
            check=AcademyTrack()
            check.begin(z["key"],ordinary("biped",z["key"],z["panel"]))
            for command in z["commands"]:
                check.advance(command)
            np.testing.assert_array_equal(state(check.e),z["state"])
            assert check.e.obs().shape==(64,) and not check.e.stop
    directory=lambda f: out/f'{f["seed"]}-{f["arm"]}'
    with ProcessPoolExecutor(workers) as pool:
        fits=list(pool.map(fit,[(out,s,bank,cutoff) for s in specs]))
        ages=[a for a in AGES if all((directory(s)/f"age-{a:04}/complete.json").is_file() for s in specs)]
        save(out/"sealed-tests.json",dict(age=ages[-1],keys=list(TEST)))
        for split,keys,grid in (("development",DEV,ages),("independent",TEST,ages[-1:])):
            jobs=[(directory(s).name,a,s["parent"],directory(s)/f"age-{a:04}/policy.pt",keys) for s in specs for a in grid]
            jobs.extend((n,None,r,ROOT/r["path"],keys) for n,r in refs.items())
            raw=list(pool.map(score,jobs))
            check_physics(raw)
            save(out/f"{split}.json",raw)
            table=[]
            for group in raw:
                item=dict(name=group["name"],age=group["age"],sha256=group["sha256"])
                for panel in (*PANEL,"pooled"):
                    selected=[r for r in group["rows"] if panel=="pooled" or r["panel"]==panel]
                    table.append(dict(**summarize(item,"B",split,selected,"fixed"),panel=panel))
            write_csv(out/f"{split}.csv",table)
    save(out/"complete.json",dict(fits=fits,common=ages,seconds=monotonic()-clock,finished=stamp()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--cutoff",type=float,required=True)
    a=p.parse_args()
    run(a.workers,a.cutoff)
