"""Same incoming trajectory, altered first reading. One approach per key."""
import csv
import hashlib
from multiprocessing import get_context
import numpy as np
from sprint80.race import ROOT, layout, race

LEVELS = (12,26,40)


def probe(job):
    key,h,r,ghost,bar = job
    physical=layout(key,"wide")
    physical[bar]=h
    cues=physical.copy()
    cues[bar]=r
    assert not ghost or bar==0
    result,e=race("vault",key,physical,cues,ghost=ghost)
    b=e.detail[bar]
    gap,torso,_,_=e.samples
    q=e.trace[:e.stop+1]
    x=q[:,0]-e.x0-e.positions[bar]
    def at(m):
        ticks=np.flatnonzero(x>=m)
        return int(ticks[0]) if len(ticks) else -1
    entry,exit=at(-4),at(4)
    seen=np.flatnonzero(x[::5]>-3.6)
    pre=5*seen[0]+1 if len(seen) else len(q)
    prefix=hashlib.sha256(q[:pre].tobytes()).hexdigest()
    a,z=at(-1),at(1)
    peak=float(max(gap[a:z if z>=0 else None],default=0)) if a>=0 else None
    def speed(i):
        return round(float((x[i]-x[i-5])*20),6) if i>=5 else None
    return [key,bar+1,h,r,ghost,prefix,entry,b["cross"],b["passed"],b["off"],
            b["land"],exit,peak,b["flight"],b["jump"] if not ghost else None,
            speed(entry),speed(exit),result["time"]]


def main():
    with (ROOT/"probes.csv").open("x") as f,get_context("fork").Pool(10) as p:
        w=csv.writer(f,lineterminator="\n")
        w.writerow("key,bar,height,read,ghost,prefix,entry,cross,passed,off,land,exit,peak,flight,jump,entry_v,exit_v,time".split(","))
        cases=[(k,h,r,0,j) for k in range(253000,253040) for j in (0,2)
               for h in LEVELS for r in LEVELS]
        cases += [(k,26,r,1,0) for k in range(253000,253040) for r in LEVELS]
        w.writerows(p.imap(probe,cases,chunksize=3))
    print(len(cases),"probe races")


if __name__=="__main__":
    main()
