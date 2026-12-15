"""Initial-state distributions from genuine, pre-cue development approaches.

No saved actions, rewards or targets enter PPO. A trainee can start at the
blocks or at an intact simulated state from just before its obstacle sensor.
"""
import argparse
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
import json
import mujoco as mj
import numpy as np
from practice import ROOT,OUT,sha,save,actor,environment,command
from measure import spec

INTEGRATION=mj.mjtState.mjSTATE_INTEGRATION

def state(env):
    z=np.empty(mj.mj_stateSize(env.model,INTEGRATION))
    mj.mj_getState(env.model,env.data,z,INTEGRATION)
    return z


def start_job(args):
    name,key=args
    file,cfg=spec("walk",name)
    assert cfg.get("hold",1)==1
    env=environment(cfg)
    action=command(actor(file),cfg)
    o,_=env.reset(options=dict(key=key,height="varied"))
    x=env.bars[0][0]
    while env.x<x-3.6:
        assert not o[18:].any()
        o,_,stop,_,_=env.step(action(o))
        if stop:
            return key,env.t,None
    assert not env.hits and not env.passed and not env.fallen
    assert env.t<env.limit and x-env.x>3.4
    z=state(env)
    t=env.t
    # Every captured state must continue identically in a new simulation.
    env2=environment(cfg)
    env2.reset(options=dict(key=key,height="varied"))
    put(env2,t,z)
    assert np.array_equal(state(env2),z)
    for _ in range(10):
        np.testing.assert_array_equal(o,env2.obs())
        u=action(o)
        o,_,stop,_,_=env.step(u)
        env2.step(u)
        np.testing.assert_array_equal(state(env2),state(env))
        if stop:
            break
    assert not env.hits
    env.close()
    env2.close()
    return key,t,z


def put(e,t,z):
    mj.mj_setState(e.model,e.data,z,INTEGRATION)
    e.t=int(t)
    e.best_x=e.x
    assert 3.4<e.bars[0][0]-e.x<=3.6 and abs(e.data.time-e.t*e.dt)<1.e-7


@lru_cache(maxsize=8)
def pool(folder):
    root=ROOT/folder
    info=json.loads((root/"manifest.json").read_text())
    assert sha(root/"states.npz")==info["sha256"]
    with np.load(root/"states.npz") as obj:
        return obj["key"],obj["t"],obj["state"]


def generate(name,folder,seed=103527,n=256,workers=2):
    path=OUT/"starts"/folder
    file,cfg=spec("walk",name)
    keys=[int(z) for z in np.random.default_rng(seed).integers(10000000,90000000,size=n)]
    assert len(set(keys))==n
    path.mkdir(parents=True,exist_ok=False)
    save(path/"setup.json",dict(source=name,weights=sha(file),keys=keys,seed=seed))
    with get_context("fork").Pool(workers) as group:
        rows=list(group.imap(start_job,[(name,k) for k in keys]))
    take=[r for r in rows if r[2] is not None]
    x,t,z=zip(*take)
    np.savez_compressed(path/"states.npz",key=x,t=t,state=z)
    save(path/"manifest.json",dict(attempted=len(rows),included=len(take),steps=sum(r[1] for r in rows),
        verification_steps=2*10*len(take),failed=[(k,d) for k,d,s in rows if s is None],
        sha256=sha(path/"states.npz")))
    print(name,len(take),"natural pre-cue approaches out of",n,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("folder")
    p.add_argument("--seed",type=int,default=103527)
    p.add_argument("-n",type=int,default=256)
    p.add_argument("-j",type=int,default=2)
    a=p.parse_args()
    generate(a.name,a.folder,a.seed,a.n,a.j)
