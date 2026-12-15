"""Check the state around changes in already screened conditions."""
import argparse
from pathlib import Path
from multiprocessing import get_context
from statistics import mean
import numpy as np
from practice import actor,command,environment,save
from measure import export,spec

ATHLETES={"mix":"physics6/steady/896","moon":"physics6/moon/768",
          "ice":"physics4/ice/896","leg":"physics8/open/2048"}


def run(job):
    event,source,key=job
    file,cfg=spec("physics",source)
    e=environment(cfg)
    u=command(actor(file),cfg)
    o,_=e.reset(options=dict(event=event,key=key))
    rows=[]
    motion=np.zeros(24)
    support=np.zeros(36)
    while True:
        for step,world in e.plan[1:]:
            offset=e.t-step
            if -25<=offset<50:
                e._motion(motion,None)
                e._support(support,None)
                v=e.view
                sx,_,sz=v.subtree_linvel[1]
                spin=v.subtree_angmom[1,1]
                feet=support[[5,11]]>.08
                rows.append(dict(source=source,event=event,key=key,step=step,offset=offset,
                                 seconds=round(e.t*e.dt,3),world=e.w,
                                 vx=sx,vz=sz,spin=spin,abs_spin=abs(spin),
                                 height=v.subtree_com[1,2],angle=abs(e.data.qpos[2]),
                                 low=min(support[1],support[7])*.40,
                                 sx=max(abs(support[2]),abs(support[8]))*4.,
                                 unsupported=int(not feet.any())))
        o,_,done,_,_=e.step(u(o))
        if done:
            break
    end=round(e.t*e.dt,3)
    for r in rows:
        r.update(finish=int(not e.fallen),end=end,next2=int(e.fallen and e.t<r["step"]+250))
    e.close()
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("-j",type=int,default=2)
    a=p.parse_args()
    a.folder.mkdir(parents=True,exist_ok=False)
    jobs=[(k,s,i) for k,s in ATHLETES.items() for i in range(92001,92033)]
    save(a.folder/"plan.json",jobs)
    with get_context("fork").Pool(a.j) as pool:
        rows=[r for batch in pool.map(run,jobs,chunksize=1) for r in batch]
    export(a.folder/"around.csv",rows)
    records=[]
    for event in ATHLETES:
        for step in sorted(set(r["step"] for r in rows if r["event"]==event)):
            for off in (0,24,49):
                for flag in (1,0):
                    group=[r for r in rows if r["event"]==event and r["step"]==step and r["offset"]==off and r["finish"]==flag]
                    if not group:
                        continue
                    row=dict(event=event,change=step*.008,after=off*.008,finish=flag,n=len(group))
                    for k in ("vx","vz","abs_spin","angle","sx","unsupported","height","next2"):
                        row[k]=round(float(mean(float(r[k]) for r in group)),3)
                    records.append(row)
                    if step==625:
                        print(*row.values(),flush=True)
    export(a.folder/"groups.csv",records)

