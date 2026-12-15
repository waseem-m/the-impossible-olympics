"""Exact counterfactuals in independent 20 s MuJoCo races. No prediction model."""
from argparse import ArgumentParser
from functools import lru_cache
import hashlib
from multiprocessing import get_context
from pathlib import Path
import time

import numpy as np
from actors import actor
from practice import command,sha
from running import Run,WALK_XML
from walk import FootSensor

BASE = Path(__file__).resolve().parent
OUT = BASE.parent/"results/rival"
ROSTER = BASE.parent/"live/specialists"
# Announcement, warning and recovery use the runner's native 8 ms decision clock.
HZ = 125
TIMES = np.arange(125,1126,50)
COUNT = len(TIMES)
REGULAR = 5
END = 20*HZ
DELAY = 2*HZ
DURATION = 7*HZ
RUNNERS = ("leg","all")
SPLIT = {
    "smoke": range(370000,370012),
    "school": range(371000,371768),
    "practice": range(372000,372256),
    "challenge": range(373000,373512),
}


@lru_cache(None)
def entrant(name):
    import json
    if name not in RUNNERS:
        raise ValueError("Choose a frozen timing-study athlete")
    spec = json.loads((ROSTER/"roster.json").read_text())["runners"][name]
    assert spec["cfg"]["task"]=="physics" and spec["cfg"]["alert"]
    assert spec["sha256"]==sha(ROSTER/spec["file"])
    return spec


def lane(name):
    row = entrant(name)
    e = Run(row["cfg"])
    assert e.limit==END and e.dt==1/HZ and e.skip==4
    return e,command(actor(ROSTER/row["file"]),row["cfg"])


def sense(e,sensor):
    q,v = e.data.qpos,e.data.qvel
    _,r,l,_ = sensor.read(e.data)
    return np.array([(q[1]-1.2)/.2,q[2]/.5,v[0]/4.,v[1]/2.,v[2]/4.,
                     float(r>=.1),float(l>=.1)],np.float32)


def simulate(name,key,j,record=False):
    e,drive = lane(name)
    when = int(TIMES[j])
    a = when+DELAY
    b = a+DURATION
    obs,_ = e.reset(options=dict(key=int(key),event="leg",move_steps=when-3*HZ))
    assert e.plan==((0,0),(a,3),(b,0))
    sensor = FootSensor(e.model)
    path = np.empty(END+1)
    path[0] = e.x
    poses = [e.data.qpos.copy()]
    states = {}
    if record:
        e.tap = lambda env,_: poses.append(env.data.qpos.copy())
    measured = np.zeros(7,np.float32)
    digest = hashlib.sha256()
    count = 0
    done = False
    while not done:
        t = e.t
        if t<=when and t>=125 and (t-125)%50==0:
            # Last unannounced state, before the runner sees its warning.
            states[t] = np.concatenate((e.data.qpos,e.data.qvel,e.data.ctrl))
            if t==when:
                measured = sense(e,sensor)
        u = drive(obs)
        if e.w==3:
            count += 1
        obs,_,done,_,_ = e.step(u)
        if record:
            expected = u.copy().astype(float)
            if a<=t<b:
                expected[3:] *= .35
            np.testing.assert_array_equal(e.data.ctrl,expected)
        digest.update(e.data.qpos.tobytes())
        path[e.t] = e.x
    path[e.t:] = e.x
    assert count==max(0,min(e.t,b)-a)
    assert np.isfinite(path).all()
    values = np.array([e.x,float(not e.fallen),e.t,count,path[b+DELAY]-path[b],
                       path[b],path[b+DELAY],path[a],float(e.t>when),
                       float(e.t>a),float(e.t>=b and not(e.fallen and e.t==b))])
    return values,measured,states,digest.hexdigest(),np.array(poses)


def block(job):
    name,key = job
    rows,inputs,proof = [],[],[]
    before = {}
    for j,t in enumerate(TIMES):
        result,sensor,states,digest,_ = simulate(name,key,j)
        for k,s in states.items():
            if k in before:
                assert np.array_equal(before[k],s), (name,key,j,k)
            else:
                before[k] = s
        assert (t in before)==bool(result[8])
        rows.append(result)
        inputs.append(sensor)
        proof.append(digest)
    return np.stack(rows),np.stack(inputs),np.array(proof)


def build(name,split,workers):
    keys = list(SPLIT[split])
    if name=="all" and split=="school":
        raise ValueError("The second athlete is reserved for transfer")
    file = OUT/(name+"-"+split+".npz")
    if file.exists():
        raise FileExistsError(file)
    start = time.monotonic()
    results = []
    with get_context("fork").Pool(workers) as pool:
        for j,x in enumerate(pool.imap(block,[(name,k) for k in keys]),1):
            results.append(x)
            if j%24==0 or j==len(keys):
                print(name,split,j,len(keys),round(time.monotonic()-start,2),flush=True)
    r,z,d = (np.stack(v) for v in zip(*results))
    OUT.mkdir(parents=True,exist_ok=True)
    with file.open("xb") as f:
        np.savez_compressed(f,keys=keys,times=TIMES,runner=entrant(name)["sha256"],
                            body=sha(WALK_XML),result=r,sensors=z,proof=d)
    print(entrant(name)["name"],"regular metres / finish",r[:,REGULAR,:2].mean(axis=0),
          "fixed min/max",r[:,:,0].mean(axis=0).min(),r[:,:,0].mean(axis=0).max(),
          "per-start hindsight",r[:,:,0].min(axis=1).mean(),flush=True)


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("split",choices=SPLIT)
    p.add_argument("--runners",choices=RUNNERS,nargs="+",default=RUNNERS)
    p.add_argument("--workers",type=int,default=4)
    a = p.parse_args()
    for name in a.runners:
        build(name,a.split,a.workers)
