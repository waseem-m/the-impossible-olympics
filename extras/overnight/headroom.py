"""Informed Switch: allow larger rare corrections without increasing near-zero exploration."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from statistics import fmean
import subprocess
from time import monotonic

import numpy as np

from actors import actor
from archive_store import artifacts
from overnight.control import AGES, SEEDS, SWITCH_EVENTS, SWITCH_PARENT, TimingLane
from refinement.evaluation import records
from refinement.residual import fit, trial
from tier1.common import read,save,sha,stamp,write_csv

CAL=range(98533000,98533008)
DEV=range(98533100,98533112)
TEST=range(98533200,98533232)


def residual(u):
    magnitude=np.abs(u)
    tail=np.maximum(magnitude-.25,0.)/.75
    return .2*u + np.sign(u)*.4*tail**2


class HeadroomLane(TimingLane):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.allocation="uniform"

    def adjust(self,u):
        margin=np.where(u>=0,1.-self.nominal,1.+self.nominal)
        return (self.nominal+margin*residual(u)).clip(-1,1)


def preflight(rec):
    rng=np.random.default_rng(98533)
    initial=rng.normal(0,.08,1_000_000).clip(-1,1)
    rms=float(np.sqrt(np.square(residual(initial)).mean()/np.square(.2*initial).mean()))
    assert np.isclose(rms,1,rtol=.01)
    np.testing.assert_allclose(residual(np.array([-1.,1.])),[-.6,.6],rtol=0,atol=1e-15)
    for key in CAL:
        for e in SWITCH_EVENTS:
            wide=trial(rec,SWITCH_PARENT,key,e,arm="wide",factory=HeadroomLane)
            normal=trial(rec,SWITCH_PARENT,key,e,arm="uniform",factory=TimingLane)
            assert wide["trace"]==normal["trace"] and wide["start"]==normal["start"]
    return rms


def score(job):
    rec,seed,arm,age,path,keys=job
    start=monotonic()
    act=None if path is None else actor(path)
    factory=HeadroomLane if arm=="wide" else TimingLane
    rs=[trial(rec,SWITCH_PARENT,k,event,act,arm,factory=factory) for event in SWITCH_EVENTS for k in keys]
    return dict(seed=seed,variant=arm,age=age,rows=rs,seconds=monotonic()-start,
                checkpoint=rec["checksum"] if path is None else sha(path))


def run(workers,cutoff):
    out=artifacts("overnight-headroom",expected=512<<20)
    out.mkdir()
    start=monotonic()
    origin=artifacts("overnight-switch")
    rec=records([SWITCH_PARENT])[SWITCH_PARENT]
    specs=[dict(seed=s,variant="wide",parent=SWITCH_PARENT,record=rec,scales=None) for s in SEEDS]
    save(out/"registration.json",dict(ages=(0,*AGES),calibration=list(CAL),development=list(DEV),
         independent=list(TEST),jobs=specs,control=sha(origin/"registration.json"),started=stamp(),
         design=".20×u up to |u|=.25, plus continuous quadratic tail to .60× headroom",
         code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()))
    save(out/"preflight.json",dict(initial_exploration_ratio=preflight(rec),zero_checks=len(CAL)*len(SWITCH_EVENTS)))
    with ProcessPoolExecutor(workers) as pool:
        fits=list(pool.map(partial(fit,factory=HeadroomLane,ages=AGES),
                           [(s,out/f'{s["seed"]}-wide',cutoff) for s in specs]))
        def cp(seed,g,a):
            return (origin if g=="uniform" else out)/f"{seed}-{g}"/f"age-{a:03}"
        common=[a for a in (0,*AGES) if all((cp(s,g,a)/"complete.json").is_file()
                                          for s in SEEDS for g in ("wide","uniform"))]
        for s in SEEDS:
            for a in common:
                pair=[read(cp(s,g,a)/"complete.json")["exposure"] for g in ("wide","uniform")]
                assert pair[0]==pair[1]
        save(out/"sealed-tests.json",dict(age=common[-1],keys=list(TEST)))
        for split,keys,grid in (("development",DEV,common),("independent",TEST,common[-1:])):
            comparisons=[(rec,s,g,a,cp(s,g,a)/"policy.pt",keys)
                         for s in SEEDS for g in ("wide","uniform") for a in grid]
            comparisons.append((rec,0,"uniform",None,None,keys))
            raw=list(pool.map(score,comparisons))
            save(out/f"{split}.json",raw)
            rows=[]
            paired={}
            for k in raw:
                for r in k["rows"]:
                    key=(r["key"],r["event"])
                    assert paired.setdefault(key,r["start"])==r["start"]
                for e in SWITCH_EVENTS:
                    rs=[r for r in k["rows"] if r["event"]==e]
                    rows.append(dict(seed=k["seed"],variant=k["variant"],age=k["age"],event=e,n=len(rs),
                         finishes=sum(r["survive"] for r in rs),metres=fmean(r["metres"] for r in rs),
                         recovery=fmean(r["recovery"] for r in rs),response=fmean(r["response"] for r in rs),
                         commands=sum(r["commands"] for r in rs),sha256=k["checkpoint"],seconds=k["seconds"]))
            write_csv(out/f"{split}.csv",rows)
    save(out/"complete.json",dict(fits=fits,common=common,seconds=monotonic()-start,finished=stamp()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--cutoff",type=float,required=True)
    a=p.parse_args()
    run(a.workers,a.cutoff)
