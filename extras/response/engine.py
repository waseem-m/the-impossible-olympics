"""Challenge the same physical controller using six honest response delays."""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys
from time import process_time

import numpy as np
import torch
from practice import sha

HERE = Path(__file__).resolve().parent
RIVAL = Path(os.environ.get("OLYMPICS_RIVAL_EXTRAS",HERE.parent)).resolve()
CHOICES = Path(os.environ.get("OLYMPICS_CHOICES_EXTRAS",HERE.parent)).resolve()
LOCK = CHOICES/"choices/evidence/locked"
IDENTITY = "fc754c075219507015701cc176670d704ab06af91abe1696f63586f5922bc702"
CHECKS = {
    "track.py":"a1cf3549b2749b78febf19921b98babf9e154ec21f094ca629aa37490952d178",
    "game.py":"490ed23d21b0939e3611a533208f7c412842a1a47115ed896b3c239335a87ee0",
    "live_test.py":"260e1b975c950952ace6184802cf83b11dfa7e6691305afc11c34952fff256ee",
    "evaluate.py":"70463780d1507258d520cfbc5bfafacd9887264959e6a45dab27532b6f0613ed",
    "collect.py":"dfa3d79b08696f01911c2b5bbddfdc04099506167c691a8059c22cf2d852ec70",
}


def references():
    if not (RIVAL/"rival/track.py").is_file():
        raise FileNotFoundError("Use the timing-rival sources via OLYMPICS_RIVAL_EXTRAS.")
    assert all(sha(RIVAL/"rival"/k)==v for k,v in CHECKS.items())
    files = ("running.py","walk.py","practice.py","live/actors.py","live/models/walker2d.xml")
    common = {f:sha(HERE.parent/f) for f in files}
    for name,digest in common.items():
        assert sha(RIVAL/name)==digest
    return common


COMMON = references()
sys.path.append(str(RIVAL))
from rival import game as g, live_test as live, track as t
assert t.BASE.parent==RIVAL

KEYS = tuple(f"{part}.{param}" for part in
             ("mlp_extractor.policy_net.0","mlp_extractor.policy_net.2","action_net")
             for param in ("weight","bias"))
LAGS = tuple(range(0,t.DELAY+1,50))
OPPONENTS = ("parent","reached")
RUNNER = "leg"
ACTOR = t.entrant(RUNNER)["sha256"]
assert ACTOR=="0479234c67e3a1e0c051c3d2b706aae6dd3535017828c558954889db76c8615a"


@lru_cache(None)
def authority():
    if not (LOCK/"selection.json").exists():
        raise FileNotFoundError("Use the alternative-decisions sources via OLYMPICS_CHOICES_EXTRAS.")
    assert sha(LOCK/"selection.json")==IDENTITY
    meta = json.loads((LOCK/"selection.json").read_text())
    assert meta["files"]["actors.npz"]==sha(LOCK/"actors.npz")
    assert tuple(meta["seeds"])==g.SEEDS and not meta["tiny"]
    return meta


@lru_cache(None)
def rival(family,seed):
    spec = authority()
    assert family in OPPONENTS and seed in g.SEEDS
    idx = spec["seeds"].index(seed)
    with np.load(LOCK/"actors.npz",allow_pickle=False) as z:
        tensors = {k:torch.from_numpy(z[f"{family}/{i}"][idx]) for i,k in enumerate(KEYS)}
    return g.StopRule(tensors)


class Response:
    """Consult the gate once per new public left warning. Never observe the hidden plan."""
    def __init__(self,base,choose):
        self.base = base
        self.choose = choose
        self.remaining = 0
        self.picked = None
        self.inputs = None
        self.masked = 0

    def __call__(self,x):
        assert x.shape==(83,)
        if x[-5]==1.:
            if self.inputs is None:
                assert x[-1]==0.
                self.inputs = x[:18].copy()
                self.picked = int(self.choose(self.inputs.copy()))
                if self.picked not in LAGS:
                    raise ValueError("Unknown delay")
                self.remaining = self.picked
            if self.remaining>0:
                x = x.copy()
                x[[-5,-1]] = 0.
                self.remaining -= 1
                self.masked += 1
        return self.base(x)


def match(key,j,choice,record=False,opponent=None):
    """Every race runs independently. With an opponent, choose the attack in real time."""
    e,drive = t.lane(RUNNER)
    assert choice is not None
    defend = Response(drive,choice)
    if opponent is not None:
        assert j is None
        obs,_ = e.reset(options=dict(key=key,event="earth"))
        sensor = t.FootSensor(e.model)
        index = 0
    else:
        assert j in range(t.COUNT)
        when = int(t.TIMES[j])
        obs,_ = e.reset(options=dict(key=key,event="leg",move_steps=when-3*t.HZ))
    path = np.empty(t.END+1)
    path[0] = e.x
    digest = hashlib.sha256()
    before = hashlib.sha256()
    controls = np.empty((t.END,6))
    expected = np.empty_like(controls)
    weak = np.zeros(t.END,bool)
    poses = [e.data.qpos.copy()] if record else []
    if record:
        e.tap = lambda env,_:poses.append(env.data.qpos.copy())
    while True:
        tick = e.t
        if j is None and tick==t.TIMES[index]:
            end = index==t.COUNT-1
            if not end:
                z = np.zeros(g.WIDTH,np.float32)
                z[index] = 1.
                z[-7:] = t.sense(e,sensor)
                end = bool(opponent(z))
            if end:
                j = index
                when = tick
                e.plan = ((0,0),(tick+t.DELAY,3),(tick+t.DELAY+t.DURATION,0))
                e.schedule = dict(e.plan)
                obs = e.obs()
            else:
                index += 1
        if j is None or tick<=when:
            before.update(e.data.qpos.tobytes()+e.data.qvel.tobytes()+e.data.ctrl.tobytes())
        weak[tick] = e.w==3
        u = defend(obs)
        expected[tick] = u
        obs,_,end,_,_ = e.step(u)
        controls[tick] = e.data.ctrl
        digest.update(e.data.qpos.tobytes())
        path[e.t] = e.x
        if end:
            break
    if j is None:
        j = t.COUNT-1
        when = int(t.TIMES[j])
    path[e.t:] = e.x
    a = when+t.DELAY
    b = a+t.DURATION
    assert (defend.inputs is not None)==(e.t>when)
    masked = min(defend.picked,max(e.t-when,0)) if defend.inputs is not None else 0
    assert defend.masked==masked
    assert np.isfinite(path).all() and not weak[:a].any() and not weak[b:].any()
    assert weak.sum()==max(0,min(b,e.t)-a)
    expected[a:min(b,e.t),3:] *= .35
    np.testing.assert_array_equal(expected[:e.t],controls[:e.t])
    assert b+2*t.HZ<=t.END
    row = dict(key=key,slot=int(j),lag=defend.picked if defend.picked is not None else -1,
               masked=masked,metres=e.x,stop=e.t,alive=int(not e.fallen),weak=int(weak.sum()),
               before=before.hexdigest(),trace=digest.hexdigest(),b=path[b],b2=path[b+2*t.HZ],
               recovery=path[b+2*t.HZ]-path[b])
    feature = np.zeros(18,np.float32) if defend.inputs is None else defend.inputs
    return row,feature,np.asarray(poses)


def assignment(job):
    method,seed,key = job
    cpu = process_time()
    j,h,x,recovery = live.play(RUNNER,key,"state",rival(method,seed))
    return dict(key=key,method=method,seed=seed,slot=j,trace=h,metres=x,recovery=recovery),process_time()-cpu


def variants(job):
    kind,key,j = job
    cpu = process_time()
    outcomes = []
    for lag in LAGS:
        row,x,_ = match(key,j,lambda _:lag)
        if not outcomes:
            inputs = x
        np.testing.assert_array_equal(x,inputs)
        assert row["lag"] in (-1,lag)
        outcomes.append(dict(**row,kind=kind,planned=lag))
    assert len({v["before"] for v in outcomes})==1
    return outcomes,inputs,process_time()-cpu
