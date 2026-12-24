"""Paired PPO engineering screens and lower-rate Leap forks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
from time import monotonic, time

import torch

from archive_store import artifacts
from athlete_audit.benchmark import ROOT
from refinement.earth import FullLearner, TimeLimit
from tier1.common import read, save, stamp, versions
from tier1.train import restore
from tier1_improvement.earth_extensions import archive_state
from tier1_improvement.evaluate import references
from tier1_improvement.fit import model_for

OPT_AGES=(0,75,150,225,300,400,500,750,1000)
LEAP_AGES=(0,75,150,225,300,400,500,700,1000)


def fit(job):
    out,n,seed,lr,opts,record,ages,cutoff=job
    path=out/n
    spec=dict(seed=seed,rate=lr,settings=opts,parent=record,versions=versions(),
              recipe="native Leap" if record else "fresh Tier 1 Earth")
    if (path/"done.json").exists():
        return read(path/"done.json")
    if path.exists():
        assert spec==read(path/"origin.json")
        complete=[int(p.name.split("-")[1]) for p in path.glob("age-*") if (p/"complete.json").is_file()]
        age=max(complete,default=0)
    else:
        path.mkdir()
        save(path/"origin.json",spec)
        age=0
    m=model_for(seed,.99 if record else .998,.95,"warm" if record else "fresh",record,age,
                learner=FullLearner,settings_override=opts)
    m.body,m.arm,m.path,m.origin,m.logs="biped","T1",path,spec,[]
    m.checkpoint_ages,m.cutoff=ages,cutoff
    m.audit=dict(poses="",worlds="",first="",falls=0,slots=0,switches=0,
                 used=[0]*4,unbroken=[0]*4,elapsed_s=0.,optimizer_s=0.)
    if record:
        parent=torch.load(ROOT/record["path"],weights_only=True,map_location="cpu")
        with torch.no_grad():
            m.policy.log_std.copy_(parent["log_std"])
    if age:
        packet,_=archive_state(path,age)
        restore(m,packet)
    m.lr_schedule=lambda _:lr
    m.before,m.started=m.audit["elapsed_s"],monotonic()
    try:
        if age==0 and not (path/"age-000"/"complete.json").is_file():
            m.persist(0)
        if age<ages[-1]:
            try:
                m.learn((ages[-1]-age)*3000,log_interval=None,reset_num_timesteps=False)
            except TimeLimit:
                pass
        end=m.num_timesteps//3000
        row=dict(name=n,seed=seed,age=end,seconds=m.audit["elapsed_s"],new_commands=end*3000,
                 optimizer_seconds=m.audit["optimizer_s"],complete=end==ages[-1],recipe=spec)
        save(path/"done.json",row)
        print(stamp(),n,end,row["seconds"],flush=True)
        return row
    finally:
        m.env.close()


def run(kind,workers,cutoff):
    names={
        "leap":[("low",.000020,{},s) for s in (190461,190462)],
        "rate":[(f"rate-{lr}-{int(norm)}",lr,dict(normalize_advantage=norm),s)
                for lr in (.00003,.00010) for norm in (False,True) for s in (190451,190452)],
        "reuse":[(f"batch-{b}-epochs-{e}",.00010,dict(batch_size=b,n_epochs=e),s)
                 for b,e in ((150,10),(300,10),(150,5),(300,20)) for s in (190451,190452)],
        "clip":[(f"ratio-{c}",.00010,dict(clip_range=c),s)
                for c in (.15,.20) for s in (190451,190452)],
    }[kind]
    record=references()["Leap"] if kind=="leap" else None
    out=artifacts("overnight-"+kind,expected=1<<28)
    out.mkdir()
    ages=LEAP_AGES if record else OPT_AGES if kind=="rate" else (0,75,150,225,300,400,500)
    jobs=[(out,f"{n}-{s}",s,l,o,record,ages,cutoff) for n,l,o,s in names]
    save(out/"registration.json",dict(kind=kind,jobs=[j[1] for j in jobs],ages=ages,
         code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),started=stamp()))
    begin=monotonic()
    with ProcessPoolExecutor(workers) as pool:
        results=list(pool.map(fit,jobs))
    save(out/"complete.json",dict(results=results,seconds=monotonic()-begin,finished=stamp()))


def run_leap(workers,cutoff):
    return run("leap",workers,cutoff)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("kind",choices=("leap","rate","reuse","clip"))
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--cutoff",type=float,required=True)
    a=p.parse_args()
    run(a.kind,a.workers,a.cutoff)
