"""Held-back timing/severity smoke tests of frozen Switch refinements."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from statistics import fmean
from time import monotonic
import subprocess

import numpy as np

from actors import actor
from archive_store import artifacts
from athlete_audit.benchmark import ROOT, contestant, geometry_hash, reader
from overnight.control import SEEDS, TimingLane
from refinement.evaluation import records
from tier1.common import LEVELS, read, save, sha, stamp, write_csv
from tier1.lane import Lane

KEYS=range(98531000,98531024)
ONSET=(2.,10.5)
LEVELS_NEW={"mild":(.40,.12,.55),"nominal":tuple(LEVELS),"hard":(.18,.03,.20)}
LAWS=("moon","ice","leg")


class Strength:
    def levels(self, values):
        self.new=values
        self.gauges[1:]=np.diag(np.array(values)-1)
        self.drive[3,3:]=values[2]

    def world(self,w):
        super().world(w)
        if w==1:
            self.model.opt.gravity[2]=self.gravity*self.new[0]
        if w==2:
            self.model.geom_friction[:,0]=self.friction*self.new[1]


class Frozen(Strength,Lane):
    pass


class Correction(Strength,TimingLane):
    pass


def measure(rec,act,key,when,law,level,variant):
    patched=variant in ("edge","uniform")
    if patched:
        e=Correction(rec,"Switch",arm=variant)
    else:
        e=Frozen("biped")
    e.levels(LEVELS_NEW[level])
    a=round(when*e.hz)
    b=a+7*e.hz
    worlds=np.zeros(e.n,dtype=np.int8)
    worlds[a:b]=law
    o,_=e.reset(options=dict(key=key,tape=worlds))
    fingerprint=geometry_hash(e)
    sense,_=reader(rec,e,20,running=True)
    poses=[e.x]
    seen=None
    try:
        while True:
            if a<=e.t<b and seen is None:
                seen=(float(e.model.opt.gravity[2]/e.gravity),
                      float(e.model.geom_friction[e.model.geom("floor").id,0]/e.friction[e.model.geom("floor").id]),
                      float(e.drive[e.w,3]))
                desired=[1.,1.,1.]
                desired[law-1]=e.new[law-1]
                np.testing.assert_allclose(seen,desired,rtol=0,atol=1e-12)
            o,_,done,_,_=e.step(act(o if patched else sense()))
            poses.append(e.x)
            if done:
                break
        cut=lambda t: poses[min(len(poses)-1,t)]
        return dict(sample=key,law=LAWS[law-1],level=level,onset=when,seconds=e.t/e.hz,
                    commands=e.t,survived=int(not e.fallen),metres=poses[-1],reached=int(e.t>a),
                    restored=int(e.t>b),response=cut(a+2*e.hz)-cut(a),recovery=cut(b+2*e.hz)-cut(b),
                    before=cut(a),during=cut(b)-cut(a),measured=seen,
                    start=fingerprint,trace=sha256(np.asarray(poses,np.float64).tobytes()).hexdigest())
    finally:
        e.close()


def score(job):
    p,scenarios=job
    clock=monotonic()
    r=p["record"]
    act=actor(p["weights"]) if p["variant"] in ("edge","uniform") else contestant(r)
    rows=[measure(r,act,key,when,law,level,p["variant"]) for key,when,law,level in scenarios]
    return dict(name=p["name"],rows=rows,worker_seconds=monotonic()-clock)


def program(workers):
    out=artifacts("overnight-switch-stress",expected=128<<20)
    out.mkdir()
    begin=monotonic()
    root=artifacts("overnight-switch")
    age=read(root/"complete.json")["common"][-1]
    rec=records(("Switch","Flux"))
    roster=[]
    for name,r in rec.items():
        base=ROOT/r["path"]
        assert sha(base)==r["checksum"]
        roster.append(dict(name=name,variant="frozen",record=r,checkpoint=r["checksum"],weights=str(base)))
    for seed in SEEDS:
        for arm in ("edge","uniform"):
            n=f"{seed}-{arm}"
            path=root/n/f"age-{age:03}"/"policy.pt"
            assert sha(path)==read(path.with_name("complete.json"))["sha256"]
            roster.append(dict(name=n,variant=arm,record=rec["Switch"],weights=str(path),checkpoint=sha(path)))
    scenarios=[(k,o,l,sev) for o in ONSET for l in range(1,4) for sev in LEVELS_NEW for k in KEYS]
    save(out/"registration.json",dict(age=age,laws=LAWS,keys=list(KEYS),onsets=ONSET,strengths=LEVELS_NEW,
            players=roster,restoration="x(b+2s)-x(b), carry last x forward after a fall",
            started=stamp(),code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()))
    jobs=[(p,scenarios[i:i+48]) for p in roster for i in range(0,len(scenarios),48)]
    with ProcessPoolExecutor(workers) as pool:
        chunks=list(pool.map(score,jobs))
    raw=[]
    for p in roster:
        selected=[x for x in chunks if x["name"]==p["name"]]
        raw.append(dict(item=p,rows=[r for g in selected for r in g["rows"]],
                        worker_seconds=sum(g["worker_seconds"] for g in selected)))
    expected={}
    data=[]
    for sample in raw:
        groups={}
        for row in sample["rows"]:
            key=(row["sample"],row["law"],row["level"],row["onset"])
            assert expected.setdefault(key,row["start"])==row["start"]
            groups.setdefault(key[1:],[]).append(row)
        for (law,level,onset),rows in sorted(groups.items()):
            data.append(dict(name=sample["item"]["name"],law=law,level=level,onset=onset,n=len(rows),
                 finishes=sum(r["survived"] for r in rows),reached=sum(r["reached"] for r in rows),
                 restored=sum(r["restored"] for r in rows),metres=fmean(r["metres"] for r in rows),
                 before=fmean(r["before"] for r in rows),during=fmean(r["during"] for r in rows),
                 response=fmean(r["response"] for r in rows),recovery=fmean(r["recovery"] for r in rows),
                 commands=sum(r["commands"] for r in rows),checkpoint=sample["item"]["checkpoint"]))
    save(out/"independent.json",raw)
    write_csv(out/"independent.csv",data)
    save(out/"complete.json",dict(seconds=monotonic()-begin,commands=sum(r["commands"] for r in data),
         scoring_worker_seconds=sum(g["worker_seconds"] for g in raw),finished=stamp()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=5)
    a=p.parse_args()
    program(a.workers)
