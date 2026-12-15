"""Measure unassisted first passes and retain touchdown exercises for PPO resets."""
import argparse
from pathlib import Path
from multiprocessing import get_context
from functools import lru_cache
import json
import numpy as np
import mujoco as mj

from practice import actor,environment,ROOT,OUT,save,sha
from measure import spec
from approach_states import INTEGRATION,state


def put(e,t,passed,z):
    """An intact physical state with a recorded clean passage, before landing."""
    mj.mj_setState(e.model,e.data,z,INTEGRATION)
    e.t=int(t)
    e.next=1
    e.passed.add(0)
    e.passages.append((0,int(passed)))
    e.best_x=e.furthest_after=e.x
    if e.cfg.get("beyond"):
        e.after=[(0,e.t+round(.28/e.dt))]
    assert abs(e.data.time-e.t*e.dt)<1.e-7
    assert e.x>e.bars[0][0]+.055 and 0<=e.t*e.skip-passed<e.skip
    assert e.clean==1 and not e.hits


def record(job):
    source,key=job
    weights,cfg=spec("walk",source)
    assert cfg.get("hold",1)==1
    act=actor(weights)
    a=environment(cfg)
    o,_=a.reset(options=dict(key=key,height="high"))
    while not a.passed:
        o,r,done,_,_=a.step(act(o))
        if done or a.hits:
            return (key,a.t,None,0,"hit" if a.hits else "early",0,0)
    t=a.t
    p=a.passages[0][1]
    z=state(a)
    b=environment(cfg)
    b.reset(options=dict(key=key,height="high"))
    put(b,t,p,z)
    # Restored and uninterrupted trajectories must match exactly. Deny any
    # role to future outcomes when deciding whether to retain this state.
    assert np.array_equal(state(a),state(b)) and not a.contacts
    checked=0
    for _ in range(16):
        np.testing.assert_array_equal(o,b.obs())
        u=act(o)
        o,r,done,_,_=a.step(u)
        _x,r2,d2,_,_=b.step(u)
        np.testing.assert_array_equal(state(a),state(b))
        assert done==d2 and r==r2
        checked+=1
        if done:
            break
    return key,t,z,p,"pass",checked,a.bars[0][1]


@lru_cache(maxsize=5)
def pool(folder):
    path=ROOT/folder
    assert sha(path/"states.npz")==json.loads((path/"manifest.json").read_text())["sha256"]
    with np.load(path/"states.npz") as a:
        return tuple(a[name] for name in ("key","t","passed","state","height"))


def generate(source,name,seed,n,jobs):
    folder=OUT/"starts"/name
    folder.mkdir(parents=True)
    keys=[int(k) for k in np.random.default_rng(seed).integers(10000000,90000000,size=n)]
    assert len(set(keys))==n
    save(folder/"setup.json",dict(keys=keys,source=source,weights=sha(spec("walk",source)[0]),seed=seed))
    with get_context("fork").Pool(jobs) as workers:
        rows=[]
        for r in workers.imap(record,[(source,k) for k in keys]):
            rows.append(r)
            if len(rows)%100==0:
                print("Landing checks",len(rows),"/",n,flush=True)
    valid=[(k,t,z,p,h) for k,t,z,p,why,c,h in rows if why=="pass"]
    failed=[(k,t,why) for k,t,z,p,why,c,h in rows if why!="pass"]
    assert valid and len(valid)+len(failed)==len(keys)
    k,t,z,p,h=zip(*valid)
    np.savez_compressed(folder/"states.npz",key=k,t=t,state=z,passed=p,height=h)
    save(folder/"manifest.json",dict(included=len(valid),attempted=n,failed=failed,steps=sum(r[1] for r in rows),
        verification_steps=2*sum(r[5] for r in rows),sha256=sha(folder/"states.npz")))
    print(source,len(valid),"/",n,"initial passes",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("name")
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("-n",type=int,default=384)
    p.add_argument("-j",type=int,default=2)
    a=p.parse_args()
    generate(a.source,a.name,a.seed,a.n,a.j)
