"""Locate the slowdown on high courses, including all failures and late passages."""
import argparse
from collections import Counter,defaultdict
from io import BytesIO
from multiprocessing import get_context
from pathlib import Path
import csv
import json
from statistics import mean
import mujoco as mj
import numpy as np
from measure import spec,trial,export
from practice import actor,environment,save


def speed_at(model,view,q,v,i):
    if i<0 or i>=len(q):
        return {}
    view.qpos[:]=q[i]
    view.qvel[:]=v[i]
    mj.mj_kinematics(model,view)
    mj.mj_comPos(model,view)
    mj.mj_comVel(model,view)
    mj.mj_subtreeVel(model,view)
    x,_,z=view.subtree_com[1]
    dx,_,dz=view.subtree_linvel[1]
    return dict(x=q[i,0]-q[0,0],height=z,lead=q[i,0]-x,dx=dx,dz=dz,
                tilt=q[i,2],spin=v[i,2],moment=view.subtree_angmom[1,1])


def inspect(job):
    name,k=job
    file,cfg=spec("walk",name)
    fp=BytesIO()
    row,bars=trial(file,cfg,k,"walk","high",record=fp)
    fp.seek(0)
    with np.load(fp) as tape:
        q,v,dt=(tape[n] for n in ("qpos","qvel","dt"))
    env=environment(cfg)
    env.reset(options={"key":k,"event":"walk","height":"high"})
    m,d=env.model,env.view
    result=[]
    for j,bar in enumerate(bars):
        at=bar["x"]
        enter=np.flatnonzero(q[:,0]-q[0,0]>=at-3.6)
        if not len(enter):
            break
        if bar["hit"]>=0:
            outcome="hit"
        elif bar["jump"]:
            outcome=("continued" if j+1<len(bars) and np.any(q[:,0]-q[0,0]>=bars[j+1]["x"]-3.6)
                     else "finished" if row["finish"] else "stopped")
        else:
            outcome="other"
        r=dict(source=name,key=k,bar=j+1,x=at,height=bar["height"],jump=bar["jump"],
               flight=bar["flight"],gap=bar["gap"],outcome=outcome,end=row["metres"],seconds=row["seconds"])
        land=bar["land"]
        for label,i in [("entry",int(enter[0])),("off",bar["off"]),("cross",bar["cross"]),
                        ("land",land),("after",bar["check"]),("stride",land+round(.75/dt) if land>=0 else -1)]:
            for part,num in speed_at(m,d,q,v,i).items():
                r[label+"_"+part]=num
        if land>=0:
            end=min(len(q)-1,land+round(1/dt))
            r["move_1s"]=q[end,0]-q[land,0]
            r["retreat_1s"]=q[end,0]-np.max(q[land:end+1,0])
        result.append(r)
    env.close()
    return result


def show(f):
    groups=defaultdict(list)
    with (f/"attempts.csv").open() as fp:
        for row in csv.DictReader(fp):
            groups[row["source"],row["outcome"]].append(row)
    print("Controller                  outcome        n   entry      takeoff     cross      landing      200ms      750ms      delta    tilt")
    for (name,event),rows in sorted(groups.items()):
        def val(k):
            nums=[float(r[k]) for r in rows if r.get(k,"")!=""]
            return f"{mean(nums):5.2f} ({len(nums):2d})" if nums else "    -     "
        print(f"{name:<27s} {event:<11s} {len(rows):3d}",*(val(k) for k in
           ("entry_dx","off_dx","cross_dx","land_dx","after_dx","stride_dx","move_1s","land_tilt")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    p.add_argument("names",nargs="*")
    p.add_argument("--start",type=int,default=91001)
    p.add_argument("-n",type=int,default=16)
    p.add_argument("-j",type=int,default=2)
    a=p.parse_args()
    if a.names:
        assert 90000<=a.start and a.start+a.n<=93000 and a.n>0
        a.dest.mkdir(parents=True,exist_ok=False)
        jobs=[(name,k) for name in a.names for k in range(a.start,a.start+a.n)]
        save(a.dest/"plan.json",jobs)
        with get_context("fork").Pool(a.j) as pool:
            out=pool.map(inspect,jobs,chunksize=1)
        export(a.dest/"attempts.csv",[r for rr in out for r in rr])
    show(a.dest)
