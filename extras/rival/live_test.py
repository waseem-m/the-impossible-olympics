"""Play the rival in the current state, without consulting a time table."""
from argparse import ArgumentParser
import hashlib
import json
from multiprocessing import get_context

import numpy as np
from walk import FootSensor
from rival.track import lane,sense,OUT,HZ,TIMES,COUNT,DELAY,DURATION
from rival.evaluate import load,trainer,ruler,assign,MODES,SEEDS,export
from rival.game import WIDTH


def play(runner,key,mode,rule):
    e,drive = lane(runner)
    obs,_ = e.reset(options=dict(key=key,event="earth"))
    sensor = FootSensor(e.model)
    assigned = None
    j = 0
    samples = [0.]
    digest = hashlib.sha256()
    while True:
        if assigned is None and e.t==TIMES[j]:
            commit = j==COUNT-1
            if not commit:
                x = np.zeros(WIDTH,np.float32)
                x[j] = 1.
                if mode=="state":
                    x[-7:] = sense(e,sensor)
                commit = bool(rule(x))
            if commit:
                assigned = j
                a = e.t+DELAY
                b = a+DURATION
                e.plan = ((0,0),(a,3),(b,0))
                e.schedule = dict(e.plan)
                obs = e.obs()
            else:
                j += 1
        obs,_,done,_,_ = e.step(drive(obs))
        digest.update(e.data.qpos.tobytes())
        samples.append(e.x)
        if done:
            break
    if assigned is None:
        assigned = COUNT-1
    b = int(TIMES[assigned]+DELAY+DURATION)
    recovery = samples[min(e.t,b+2*HZ)]-samples[min(e.t,b)]
    return assigned,digest.hexdigest(),e.x,recovery


def test(job):
    folder,mode,seed,name,tiny = job
    select = json.loads((OUT/folder/"selection.json").read_text())
    assert select["tiny"]==tiny
    _,directory = trainer(folder,mode,select["mode"][mode],seed,tiny)
    policy = ruler(directory/"final.pt")
    tab = load(name,"smoke" if tiny else "challenge")
    plan = assign(tab,mode,policy)
    count = 2 if tiny else 8
    rows = []
    for i,k in enumerate(tab.keys[:count]):
        j,h,x,r = play(name,int(k),mode,policy)
        assert j==plan[i] and h==tab.proof[i,j]
        assert x==tab.outcomes[i,j,0] and r==tab.outcomes[i,j,4]
        rows.append(dict(name=name,mode=mode,seed=seed,key=k,announce=TIMES[j]/HZ,
                         metres=x,recovery=r,trace=h))
    return rows


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("folder")
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--tiny",action="store_true")
    a = p.parse_args()
    jobs = [(a.folder,m,s,n,a.tiny) for s in (SEEDS[:1] if a.tiny else SEEDS)
            for m in MODES for n in ("leg","all")]
    with get_context("fork").Pool(a.workers) as pool:
        outcomes = [r for batch in pool.imap(test,jobs) for r in batch]
    export(OUT/a.folder/"online.csv",outcomes)
    print(len(outcomes),"live sequences matched by action, qpos hash, distance and recovery")
