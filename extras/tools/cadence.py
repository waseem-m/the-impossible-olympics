"""Spacing of torso peaks in the natural run-up, from unedited physics ticks."""
from argparse import ArgumentParser
from io import BytesIO
from multiprocessing import get_context
from pathlib import Path
from collections import defaultdict
import numpy as np
from measure import spec,trial,export
from practice import save,sha


def sample(job):
    source,key=job
    tape=BytesIO()
    record,_=trial(*spec("walk",source),key,"walk","high",full=False,record=tape)
    tape.seek(0)
    with np.load(tape) as t:
        q=t["qpos"]
        v=t["qvel"]
        dt=float(t["dt"])
        route=t["bars"]
    x=q[:,0]-q[0,0]
    # Before the 3.6 m cue and at least two metres after the previous
    # centre, look for local maxima of torso height. Treat minima as
    # real troughs only if the torso drops at least 6 cm on each side.
    is_peak=(v[:-1,1]>0)&(v[1:,1]<=0)
    apices=np.flatnonzero(is_peak)+1
    events=[]
    for bar,(end,_) in enumerate(route):
        start=(0. if bar==0 else route[bar-1,0])+2.
        right=end-3.6
        indices=apices[(x[apices]>=start)&(x[apices]<=right)]
        for a,b in zip(indices,indices[1:]):
            drop=min(q[a,1],q[b,1])-min(q[a:b,1])
            if not drop>=.06 or (b-a)*dt<.18 or x[b]<=x[a]:
                continue
            events.append(dict(source=source,key=key,bar=bar+1,x=end,first=a,next=b,
                     distance=x[b]-x[a],period=(b-a)*dt,first_gap=end-x[a],
                     second_gap=end-x[b],drop=drop,digest=record["digest"]))
    return events


def summary(rows):
    result=[]
    by=defaultdict(list)
    for r in rows:
        by[r["source"]].append(r)
    for source,group in by.items():
        entry=dict(source=source,peaks=len(group),starts=len({r["key"] for r in group}))
        for k in ("distance","period","drop"):
            q=np.percentile([r[k] for r in group],[10,50,90])
            entry.update({f"{k}{p}":f"{v:.4f}" for p,v in zip([10,50,90],q)})
        result.append(entry)
        print(source,len(group),entry["starts"],"peak spacing, m",
              [entry["distance"+str(i)] for i in (10,50,90)],"time",entry["period50"])
    return result


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("source",nargs="+")
    p.add_argument("-j",type=int,default=1)
    a=p.parse_args()
    jobs=[(s,k) for s in a.source for k in range(92001,92025)]
    a.out.mkdir(parents=True,exist_ok=False)
    save(a.out/"plan.json",jobs)
    with get_context("fork").Pool(a.j) as pool:
        result=[r for group in pool.map(sample,jobs,chunksize=1) for r in group]
    export(a.out/"peaks.csv",result)
    export(a.out/"summary.csv",summary(result))
    save(a.out/"done.json",dict(jobs=len(jobs),rows=len(result),sha=sha(a.out/"peaks.csv")))

