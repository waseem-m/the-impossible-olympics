"""Paired Leap diagnoses. Change the sensor clock or cue; keep physics identical."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from statistics import fmean

import numpy as np

from athlete_audit.benchmark import CONFIRM, Lane, contestant, geometry_hash, put, read, reader
from tier1.sprint import heat

# The primary diagnostics are fixed without inspecting the benchmark ranks.
CASES = (
    ("Leap","earth",20,False,False), ("Leap","earth",12,False,False),
    ("Leap","earth",40,False,False), ("Leap","earth",20,False,True),
    ("Spring","earth",20,False,False), ("Tempo","earth",20,False,False),
    ("Stride","earth",20,False,False), ("Switch","earth",20,False,False),
    ("Leap","moon_ice",20,False,False), ("Tempo","moon_ice",20,False,False),
    ("Switch","moon_ice",20,False,False), ("Switch","moon_ice",20,True,False),
    ("Flux","moon_ice",20,False,False), ("Flux","moon_ice",20,True,False),
    ("horizon/fast/256","earth",20,False,False),
    ("allowance/room0/1664","earth",20,False,False),
    ("biped-running 86201-T1","earth",20,False,False),
    ("biped-running 86202-T1","earth",20,False,False),
    ("biped-running 86203-T1","earth",20,False,False),
)


def analyze(job):
    key, record, case = job
    name,event,clock,warning,ghost=case
    e=Lane("biped")
    act=contestant(record)
    history=[]
    state={}
    def command(_):
        if not state:
            sense,s=reader(record,e,clock,running=True,warning=warning)
            state.update(sense=sense,sensor=s,physics=geometry_hash(e))
            if warning and s is not None:
                s.plan=tuple((int(j),int(e.tape[j])) for j in np.r_[0,np.flatnonzero(np.diff(e.tape))+1])
            if ghost:
                assert s is not None
                s.bars=((6.,.12),(13.,.22),(20.,.32))
        s=state["sensor"]
        if ghost and s.next<len(s.bars) and e.x>s.bars[s.next][0]+.75:
            s.passages.append((s.next,e.t*e.skip))
            s.next+=1
        action=act(state["sense"]())
        history.append(float(np.mean(np.abs(action))))
        return action
    try:
        summary, poses, tape=heat(e,command,key,event,record=True)
    finally:
        e.close()
    x=poses[:,0]-poses[0,0]
    one=x[min(e.hz,len(x)-1)]
    two=x[min(2*e.hz,len(x)-1)]
    first=poses[:min(2*e.hz+1,len(x))]
    return {**summary,"name":name,"clock":clock,"warning":warning,"ghost":ghost,
            "physics":state["physics"],"tape":sha256(tape.tobytes()).hexdigest(),
            "d1":float(one),"d2":float(two),"base_height_first_two":float(first[:,1].mean()),
            "tilt_rms_first_two":float(np.sqrt(np.mean(first[:,2]**2))),
            "motor_mean":float(fmean(history)),
            "retained_speed":float(summary["metres"]/summary["time"])}


def main(folder,workers):
    reg=read(folder/"registration.json")
    by_name={}
    for r in reg["records"]:
        for alias in [r]+r["aliases"]:
            by_name.setdefault(alias["name"],r)
    assert all(name in by_name for name,*_ in CASES)
    jobs=[(k,by_name[c[0]],c) for c in CASES for k in CONFIRM[:48]]
    with ProcessPoolExecutor(workers) as pool:
        scores=list(pool.map(analyze,jobs,chunksize=4))
    for field in ("start","physics","tape"):
        for k in CONFIRM[:48]:
            for ev in ("earth","moon_ice"):
                assert len({r[field] for r in scores if r["key"]==k and r["event"]==ev})==1
    put(folder/"leap-diagnostic.json",scores)
    print("Verified",len(scores),"paired diagnostic races",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    main(a.folder,a.workers)
