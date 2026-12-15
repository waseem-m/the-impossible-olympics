"""Separate contact time-step sensitivity using only frozen development controllers."""
import argparse
import hashlib
import json
from pathlib import Path
from multiprocessing import get_context
from statistics import mean,stdev
from math import sqrt
import numpy as np
from compare import verify
from practice import OUT,ROOT,command,actor,sha,save
from measure import spec,export,trial,judge,sample_bars
from running import Run

KEYS=tuple(range(92101,92125))
FACTORS=(1,2,4)
ROLES=("race","teach")


class Resolution(Run):
    def __init__(self,cfg,factor):
        assert factor in FACTORS and cfg["task"] in ("cat","walk")
        self.factor_steps=factor
        super().__init__(cfg)

    def _load(self,x0):
        # This independent evaluator has no effect on Run or any trained model.
        self.skip=5 if self.cat else 4
        super()._load(x0)
        self.model.opt.timestep/=self.factor_steps
        self.skip*=self.factor_steps
        assert self.dt==self.skip*self.model.opt.timestep


def simulate(task,role,source,key,factor):
    file,cfg=spec(task,source)
    assert cfg["task"]==task
    runner=Resolution(cfg,factor)
    policy=command(actor(file),cfg)
    o,_=runner.reset(options=dict(key=key,event=task,height="high"))
    runner.collect=True
    first=hashlib.sha256()
    for a in (runner.data.qpos,runner.data.qvel,np.array(runner.bars)):
        first.update(a.tobytes())
    digest=hashlib.sha256()
    q=[runner.data.qpos.copy()]
    d=runner.data
    def tap(env,t):
        q.append(d.qpos.copy())
    runner.tap=tap
    dt=runner.model.opt.timestep
    while True:
        u=policy(o)
        o,_,done,_,_=runner.step(u)
        for a in (u,d.ctrl,d.qpos,d.qvel):
            digest.update(a.tobytes())
        if done:
            break
    assert len(q)==1+runner.skip*runner.t
    assert abs(d.time-runner.dt*runner.t)<1.e-7
    assert not runner.train and np.isfinite(q).all()
    states=np.array(q)
    gap,z,ground,contacts=sample_bars(runner,states)
    detail=judge(runner,states,gap,z,ground,contacts)
    assert len(detail)==7
    res=dict(task=task,label=role,source=source,key=key,factor=factor,dt_ms=dt*1000,
             steps_per_period=runner.skip,period_ms=runner.dt*1000,
             action_period_ms=runner.dt*cfg.get("hold",1)*1000,first=first.hexdigest(),
             seconds=round(runner.dt*runner.t,6),metres=runner.x,finish=int(not runner.fallen),
             jumps=sum(r["jump"] for r in detail),hits=sum(r["hit"]>=0 for r in detail),
             clean=sum(r["clean"] for r in detail),peak_overlap_mm=max(0.,float(-1000*gap.min())),
             floor_pct=float(100*np.mean(gap<0)),ticks=len(gap),digest=digest.hexdigest())
    runner.close()
    if factor==1:
        row,bars=trial(file,cfg,key,task,"high")
        for c in ("seconds","metres","finish","hits","jumps","clean","digest"):
            assert row[c]==res[c],(task,key,c)
        assert bars==detail
    return res


def experiments(case):
    rows=[simulate(*case,k) for k in FACTORS]
    for field in ("first","period_ms","action_period_ms"):
        assert len({r[field] for r in rows})==1
    return rows


def describe(data):
    for task,label in dict.fromkeys((r["task"],r["label"]) for r in data):
        rr=[r for r in data if (r["task"],r["label"])==(task,label)]
        baseline={r["key"]:r for r in rr if r["factor"]==1}
        for f in FACTORS:
            rows=[r for r in rr if r["factor"]==f]
            assert len(baseline)==len(rows) and {r["key"] for r in rows}==baseline.keys()
            result=dict(task=task,label=label,source=rows[0]["source"],n=len(rows),factor=f,
                        dt_ms=rows[0]["dt_ms"],action_period_ms=rows[0]["action_period_ms"])
            for k in ("jumps","finish","metres","peak_overlap_mm","floor_pct","hits"):
                delta=[r[k]-baseline[r["key"]][k] for r in rows]
                result[k]=mean(r[k] for r in rows)
                result["change_"+k]=mean(delta)
                result["se_"+k]=stdev(delta)/sqrt(len(delta)) if len(delta)>1 else None
            yield result


def execute(out,workers,preview=False):
    if preview:
        jobs=[("cat","sample","flying/gauge/384",91002),("walk","sample","reserve/again/384",91004)]
    else:
        verify()
        choices=json.loads((ROOT/"design"/"choices.json").read_text())
        jobs=[(t,r,choices[t][r],k) for k in KEYS for r in ROLES for t in ("cat","walk")]
    assert not out.exists()
    with get_context("fork").Pool(workers) as pool:
        rr=[r for case in pool.imap(experiments,jobs,chunksize=1) for r in case]
    out.mkdir(parents=True)
    export(out/"paired.csv",rr)
    export(out/"sensitivity.csv",list(describe(rr)))
    save(out/"done.json",dict(preview=preview,cases=len(jobs),checks=len(rr),
                             files={p.name:sha(p) for p in sorted(out.iterdir())}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preview",action="store_true")
    p.add_argument("--out",type=Path)
    p.add_argument("-j",type=int,default=4)
    a=p.parse_args()
    execute(a.out or OUT/"checks"/("sensitivity_preview" if a.preview else "sensitivity"),a.j,a.preview)
