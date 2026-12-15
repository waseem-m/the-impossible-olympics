"""Frozen Walker2d feasibility check only. Clock ticks are 2 ms here."""
import csv
import sys
import json
from multiprocessing import get_context
import numpy as np
from practice import actor,sha
from running import Run
from measure import sample_bars,judge
from sprint80.race import layout,adjudicate,HOME,ROOT


class Walker(Run):
    def _load(self,x0):
        self.bars=tuple((10*i,h/100) for i,h in enumerate(self.layout,1))
        super()._load(x0)

    def record(self,e,tick):
        q=e.data.qpos
        if self.stop:
            return
        self.trace[tick]=q
        if not (.8<q[1]<2 and abs(q[2])<1):
            self.fall_tick=tick
        if q[0]-e.x0>=self.line_x:
            self.line=tick
        if self.fall_tick or self.line or e.hits or tick==15000:
            self.stop=tick


def trial(inputs):
    key,read,count=inputs
    meta=json.loads((HOME/"weights/spring.json").read_text())
    file=HOME/"weights/spring.pt"
    assert sha(file)==meta["sha"]
    cfg=meta["cfg"]
    if read:
        cfg["constant_cm"]=read
    e=Walker(cfg,20)
    e.layout=layout(key,"wide")[:count]
    e.line_x=10*(count+1)
    e.limit=3750
    obs,_=e.reset(options=dict(key=key))
    e.stop=e.fall_tick=e.line=None
    e.trace=np.empty((15001,9))
    e.trace[0]=e.data.qpos
    e.tap=e.record
    policy=actor(file)
    while not e.stop:
        obs=e.step(policy(obs))[0]
    q=e.trace[:e.stop+1]
    e.contacts=[(j,t) for j,t in e.contacts if t<=e.stop]
    e.passages=[(j,t) for j,t in e.passages if t<=e.stop]
    bars=judge(e,q,*sample_bars(e,q))
    result=adjudicate(bars,e.line,e.fall_tick,15000)
    return [key,read or "true",result["time"],result["reason"],result["jumps"],
            float(q[-1,0]-e.x0),sum(b["jump"] for b in bars)]


if __name__=="__main__":
    short="--short" in sys.argv
    with (ROOT/("spring-short.csv" if short else "spring.csv")).open("x") as f,get_context("fork").Pool(4) as p:
        w=csv.writer(f,lineterminator="\n")
        w.writerow("key,reading,ticks,reason,prefix,x,jumps".split(","))
        w.writerows(p.imap(trial,[(i,r,3 if short else 7) for i in range(255000,255040) for r in [None,26,40]]))
    print("120 biped feasibility lanes")
