"""Factorial deployment ablation of the frozen gated Switch controllers."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
from time import monotonic

import numpy as np

from actors import actor
from archive_store import artifacts
from refinement.evaluation import records
from refinement.residual import CorrectionLane, SEEDS, SWITCH_PARENT
from tier1.common import read, save, sha, stamp, write_csv
from tier1.sprint import heat
from tier1_improvement.frozen_diagnostics import digest, state

KEYS=tuple(range(98477200,98477224))
EVENTS=("moon_ice","ice_moon")
CELLS=("neither","early","late","both")


class PhaseLane(CorrectionLane):
    def __init__(self, record, arm):
        super().__init__(record,SWITCH_PARENT,arm="gated")
        self.phases={}
        self.entered=0
        self.previous_law=0
        self.arm_to_use=arm

    def step(self, action):
        if self.w!=self.previous_law and self.w:
            self.entered+=1
            self.phases[self.entered]=[self.t,digest(state(self))]
        self.previous_law=self.w
        active=(self.arm_to_use=="both" or self.arm_to_use=="early" and self.entered==1 or
                self.arm_to_use=="late" and self.entered>=2)
        return super().step(action if active else np.zeros(6,dtype=np.float32))


def score(job):
    key,event,record,heads=job
    result=[]
    def one(policy,cell,seed):
        env=PhaseLane(record,cell)
        try:
            info=heat(env,policy,key,event)
            return dict(**info,cell=cell,seed=seed,phases=env.phases)
        finally:
            env.close()
    base=one(lambda _:np.zeros(6,dtype=np.float32),"neither",None)
    result.append(base)
    for seed,path in heads:
        policy=actor(Path(path))
        early,late,both=[one(policy,cell,seed) for cell in CELLS[1:]]
        assert len({r["start"] for r in (base,early,late,both)})==1
        assert base["phases"].get(1)==early["phases"].get(1)==late["phases"].get(1)==both["phases"].get(1)
        assert base["phases"].get(2)==late["phases"].get(2)
        assert early["phases"].get(2)==both["phases"].get(2)
        result.extend((early,late,both))
    return result


def run(workers):
    begin=monotonic()
    out=artifacts("three-hour-medley-ablation")
    out.mkdir()
    source=artifacts("three-hour-correction-switch")
    record=records([SWITCH_PARENT])[SWITCH_PARENT]
    heads=[(seed,source/f"{seed}-gated/age-300/policy.pt") for seed in SEEDS]
    for _,path in heads:
        assert sha(path)==read(path.parent/"complete.json")["sha256"]
    save(out/"registration.json",dict(keys=KEYS,events=EVENTS,
         heads={s:sha(p) for s,p in heads},parent=record["checksum"],
         code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
         interpretation="Exploratory. All three previously registered heads. Test early and late activation as a 2x2, on fresh keys. The early and late conditional controller effects have separately verified identical prefixes."))
    with ProcessPoolExecutor(workers) as pool:
        traces=list(pool.map(score,[(k,e,record,heads) for e in EVENTS for k in KEYS]))
    save(out/"raw.json",traces)
    table=[]
    for e in EVENTS:
        group=[trial for trial in traces if trial[0]["event"]==e]
        for s in SEEDS:
            sets={}
            for cell in CELLS:
                sets[cell]=[next(r for r in batch if r["cell"]==cell and r["seed"] in (s,None))
                            for batch in group]
            for metric in ("metres","survive","recovery"):
                arrays={c:np.array([r[metric] for r in rr]) for c,rr in sets.items()}
                effect=arrays["both"]-arrays["early"]-arrays["late"]+arrays["neither"]
                table.append(dict(event=e,seed=s,metric=metric,**{k:float(np.mean(a)) for k,a in arrays.items()},
                                  interaction=float(np.mean(effect)),trials=len(group),
                                  reach_second_base=sum(2 in r["phases"] for r in sets["neither"]),
                                  reach_second_early=sum(2 in r["phases"] for r in sets["early"])))
    write_csv(out/"summary.csv",table)
    save(out/"complete.json",dict(seconds=monotonic()-begin,commands=sum(r["commands"] for rr in traces for r in rr),
                                  hashes={k:sha(out/k) for k in ("registration.json","raw.json","summary.csv")},
                                  finished=stamp()))
    print(stamp(),"Medley ablation complete",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=4)
    run(p.parse_args().workers)
