"""Earth speed refinement with locally calibrated velocity tracking."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from math import exp
from statistics import fmean
import subprocess
from time import monotonic

import numpy as np

from actors import actor
from archive_store import artifacts
from athlete_audit.benchmark import contestant
from refinement.evaluation import records
from refinement.residual import CorrectionLane, EARTH_PARENT, fit, trial
from tier1.common import save,sha,stamp,write_csv
from tier1.sprint import heat

SEEDS=(193801,193802,193803)
CAL=range(98581000,98581012)
DEV=range(98581100,98581112)
TEST=range(98581200,98581248)
AGES=(75,150,300,500,750,1000)
FROZEN=(EARTH_PARENT,"Leap","memory.progressive.4114@384")


def tracking(speed,cal):
    centre,target,width,multiplier,offset=cal
    return centre+multiplier*(exp(-((speed-target)/width)**2)-offset)


class PaceLane(CorrectionLane):
    def step(self,u):
        before=float(self.data.qpos[0])
        obs,reward,done,truncated,info=super().step(u)
        if self.variant=="target":
            speed=(float(self.data.qpos[0])-before)*self.hz
            reward+=tracking(speed,self.scales)-speed
        return obs,reward,done,truncated,info


def tune(rec):
    zero=lambda _: np.zeros(6,dtype="f")
    speed=[]
    receipts=[]
    for k in CAL:
        env=CorrectionLane(rec,EARTH_PARENT)
        try:
            row,poses,_=heat(env,zero,k,"earth",record=True)
            if row["survive"]:
                speed.extend(np.diff(poses[625:1876,0])*125)
            receipts.append(dict(key=k,metres=row["metres"],finish=row["survive"],trajectory=row["trace"]))
        finally:
            env.close()
    assert len(speed)>5000
    centre=float(np.median(speed))
    target,width=centre+1.,1.5
    offset=exp(-((centre-target)/width)**2)
    multiplier=width**2/(2*(target-centre)*offset)
    scale=(centre,target,width,multiplier,offset)
    assert abs(tracking(centre,scale)-centre)<1e-12
    assert abs((tracking(centre+.0001,scale)-tracking(centre-.0001,scale))/.0002-1)<1e-8
    assert tracking(target,scale)>tracking(centre,scale) and tracking(target+1,scale)<tracking(target,scale)
    return scale,receipts


def score(item):
    rec,name,variant,age,weights,keys=item
    start=monotonic()
    command=None if weights is None else actor(weights)
    data=[trial(rec,EARTH_PARENT,k,"earth",command,variant,measure=True) for k in keys]
    return dict(name=name,variant=variant,age=age,rows=data,seconds=monotonic()-start,
                checkpoint=rec["checksum"] if weights is None else sha(weights))


def main(workers,cutoff):
    out=artifacts("overnight-pace",expected=512<<20)
    out.mkdir()
    start=monotonic()
    registry=records(FROZEN)
    rec=registry[EARTH_PARENT]
    cal,probes=tune(rec)
    save(out/"calibration.json",dict(coefficients=cal,rows=probes,commands=2500*len(CAL)))
    specs=[dict(seed=s,variant=v,parent=EARTH_PARENT,record=rec,scales=cal)
           for s in SEEDS for v in ("direct","target")]
    save(out/"registration.json",dict(jobs=specs,ages=(0,*AGES),calibration=list(CAL),dev=list(DEV),
         independent=list(TEST),started=stamp(),code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
         setting="6x500 PPO, .00003, .998/.95, 150x10, ratio .20; same correction head and health/effort",
         intervention="Replace instantaneous velocity in reward only; match value and derivative at frozen parent median"))
    def folder(s):
        return out/f'{s["seed"]}-{s["variant"]}'
    with ProcessPoolExecutor(workers) as pool:
        fits=list(pool.map(partial(fit,factory=PaceLane,ages=AGES,gamma=.998),
                           [(s,folder(s),cutoff) for s in specs]))
        common=[a for a in (0,*AGES) if all((folder(s)/f"age-{a:03}/complete.json").is_file() for s in specs)]
        save(out/"sealed-tests.json",dict(age=common[-1],keys=list(TEST)))
        for split,keys,grid in (("development",DEV,common),("independent",TEST,common[-1:])):
            jobs=[(rec,str(s["seed"]),s["variant"],a,folder(s)/f"age-{a:03}/policy.pt",keys) for s in specs for a in grid]
            jobs.extend((r,n,"frozen",None,None,keys) for n,r in registry.items())
            raw=list(pool.map(score,jobs))
            save(out/f"{split}.json",raw)
            tab=[]
            verified={}
            for r in raw:
                rs=r["rows"]
                for entry in rs:
                    assert verified.setdefault(entry["key"],entry["start"])==entry["start"]
                tab.append(dict(name=r["name"],variant=r["variant"],age=r["age"],n=len(rs),
                    finishes=sum(x["survive"] for x in rs),metres=fmean(x["metres"] for x in rs),
                    seconds=fmean(x["time"] for x in rs),early_metres=fmean(x["d2"] for x in rs),
                    mid_mps=fmean(x["mid_speed"] for x in rs),late_mps=fmean(x["late_speed"] for x in rs),
                    work=fmean(x["work"] for x in rs),loaded_slip=fmean(x["loaded_slip"] for x in rs),
                    commands=sum(x["commands"] for x in rs),checkpoint=r["checkpoint"],worker_seconds=r["seconds"]))
            write_csv(out/f"{split}.csv",tab)
    save(out/"complete.json",dict(fits=fits,common=common,seconds=monotonic()-start,finished=stamp()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--cutoff",type=float,required=True)
    a=p.parse_args()
    main(a.workers,a.cutoff)
