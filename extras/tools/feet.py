"""Which foot clips the bar? Diagnose approaches on practice starts only."""
from io import BytesIO
from collections import Counter
from argparse import ArgumentParser
from multiprocessing import get_context
from pathlib import Path
from statistics import mean
import numpy as np
from practice import save
from measure import spec,trial,export
from geometry import axes,distance


def examine(job):
    who,key=job
    file,cfg=spec("walk",who)
    tape=BytesIO()
    record,bars=trial(file,cfg,key,"walk","high",record=tape)
    tape.seek(0)
    with np.load(tape) as data:
        q=data["qpos"]
        v=data["qvel"]
    p,rad,parts,dt=axes("walk",q)
    x=q[:,0]-q[0,0]
    z=(p[...,1].min(axis=-1)-rad)
    feet=np.array([i for i,n in enumerate(parts) if n.startswith("foot")])
    foot_x=p[...,0][:,feet].mean(axis=-1)
    assert foot_x.shape==(len(q),2)
    out=[]
    for r in bars:
        where,h=r["x"],r["height"]
        idx=np.flatnonzero(x>where-3.6)
        if not len(idx):
            break
        t=idx[0]
        hit=r["hit"]>=0
        # Approximate the closest capsule at the first solver hit using
        # positions at that physics tick and the next. RK4 can touch in
        # between those two instants. No collision decision uses this label.
        if hit:
            begin=r["hit"]
            end=begin+2
        else:
            begin=max(t,r["cross"]-225)
            end=r["cross"]+225 if r["cross"]>=0 else len(q)
        if end<=begin:
            continue
        d=distance(p[begin:end],rad,where,h)
        i,k=np.unravel_index(d.argmin(),d.shape)
        tick=begin+i
        name=parts[k]
        lag="other"
        if k in feet:
            lag="front" if (k==feet[0])==(foot_x[tick,0]>foot_x[tick,1]) else "back"
        pre=tick-round(.16/dt)
        sample=dict(source=who,key=key,bar=r["bar"],where=where,h=h,entry=t,
                    vx=v[t,0],vz=v[t,1],side=float(foot_x[t,0]-foot_x[t,1]),
                    left=float(z[t,feet[1]]),right=float(z[t,feet[0]]),
                    tick=tick,nearest=name,which=lag,closest=d[i,k],
                    forward=x[tick]-where,above=z[tick,k]-h,velocity=v[tick,1],
                    gather=float(z[max(0,pre),:].min()),maxgap=float(z[t:tick+1].min(axis=1).max()),
                    jump=int(r["jump"]),hit=int(hit),clean=int(r["clean"]),passed=int(r["passed"]>=0),
                    finish=int(record["finish"]),end=record["metres"])
        out.append(sample)
    return out


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("who",nargs="+")
    p.add_argument("--start",type=int,default=91001)
    p.add_argument("-n",type=int,default=24)
    p.add_argument("-j",type=int,default=1)
    a=p.parse_args()
    assert a.start>=90000 and a.start+a.n<=92300 and a.n>0
    a.out.mkdir(parents=True,exist_ok=False)
    jobs=[(s,k) for s in a.who for k in range(a.start,a.start+a.n)]
    save(a.out/"plan.json",jobs)
    with get_context("fork").Pool(a.j) as pool:
        rows=[r for group in pool.map(examine,jobs,chunksize=1) for r in group]
    export(a.out/"feet.csv",rows)
    for s in a.who:
        group=[r for r in rows if r["source"]==s]
        print(s,len(group),"approaches")
        for flag in ("jump","hit"):
            rr=[r for r in group if r[flag]]
            print(flag,len(rr),Counter((r["nearest"],r["which"]) for r in rr))
            if rr:
                print({k:round(mean(r[k] for r in rr),3) for k in ("h","vx","vz","side","forward","above","velocity","gather","maxgap")})

