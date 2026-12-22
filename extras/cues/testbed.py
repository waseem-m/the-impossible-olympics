"""Direct integrations under independent observation, clock, geometry and scoring choices."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from functools import lru_cache
import json

import numpy as np
import torch

from actors import actor
from academy.environment import Lesson, layout, track
from academy.exam import adjudicate, first, geometry, trial, RADII
from academy.export import KEYS, SHAPES, fingerprint
from academy.train import sha
from geometry import distance


BLOCK = range(411000,411096)
KEYS24 = BLOCK[:24]
SEEDS = tuple(range(4101,4117))
METHODS = ("plain","coach","recent","review","late","direct","progressive")
HOURS = (28,64,96,112,128)
BASIC = ("flat8","flat12","cue8","cue12")
PARTS = ("first","later","early","late-bar","constant","reverse","zero-height",
         "before","after","one-frame","freeze","hold-clock","gate-only")
ORIGINAL = ("run","stride","race")
HERE = Path(__file__).resolve().parent
RECORD = HERE/"evidence"


def load(path):
    return json.loads(path.read_text())


def digest(a):
    return sha256(a.tobytes()).hexdigest()


def raw(root,method,seed,unit=128):
    assert method in METHODS and seed in SEEDS
    d = root/("field" if method in METHODS[-2:] else "study")/f"{method}-{seed}"
    info = load(d/"complete.json")
    assert info["setup"]==sha(d/"setup.json")
    cfg = load(d/"setup.json")
    assert cfg["arm"]==method and cfg["seed"]==seed
    k = str(3*unit)
    path = d/f"{k}.pt"
    assert sha(path)==info["marks"][k]
    return path


@lru_cache(None)
def identity(path):
    w = torch.load(path, weights_only=True, map_location="cpu")
    items = [w[k].numpy() for k in KEYS]
    assert all(v.shape==size and np.isfinite(v).all() for v,size in zip(items,SHAPES,strict=True))
    return fingerprint(items)


@dataclass
class Tape:
    row: dict
    poses: np.ndarray
    obs: np.ndarray
    actions: np.ndarray
    bars: tuple


def gate(e):
    """Apply the space test before refreshing the local cue at an 8 ms command boundary."""
    if e.next<len(e.bars) and e.x>e.bars[e.next][0]:
        e.geometry()
        a,ids = e.view,e.ids
        rear = a.geom_xpos[ids,0]-abs(a.geom_xmat[ids,2])*e.halves-e.radii
        if np.min(rear)>e.bars[e.next][0]+.055:
            e.next += 1


def scene(mode,key):
    assert mode in BASIC+PARTS+("solid",)
    e = Lesson(record=True)
    # The declaration below selects the physical model. The clock and observation
    # overrides below never mutate the cached MuJoCo model or its collision flags.
    e.begin("race" if mode=="solid" else "run",key)
    e.line = np.inf
    e.limit = 1000
    if mode=="solid":
        e.trace = e.trace[:4001]
    elif not mode.startswith("flat") and mode!="freeze":
        e.bars = layout("race",key)
        if mode in ("early","late-bar"):
            x,h = e.bars[0]
            e.bars = ((x+(-1 if mode=="early" else 1),h),*e.bars[1:])
    assert len(e.trace)==4001
    assert len(e.gates)==(3 if mode=="solid" else 0)
    assert e.model is track(e.bars if mode=="solid" else ())
    return e


def input_at(e,mode,shown):
    z = e.obs()
    if mode in ("hold-clock","freeze"):
        z[17] = 1.
    elif mode not in ("flat8","cue8"):
        z[17] = 1.-e.t/1500
    if not z[22]:
        return z
    idx = e.next
    if mode in ("first","one-frame","before","after") and idx>0:
        z[22:] = 0
    elif mode=="later" and idx==0:
        z[22:] = 0
    elif mode=="before" and e.x>=e.bars[idx][0]:
        z[22:] = 0
    elif mode=="after" and e.x<e.bars[idx][0]:
        z[22:] = 0
    elif mode=="one-frame" and shown:
        z[22:] = 0
    elif mode=="constant":
        z[24] = .66
    elif mode=="zero-height":
        z[24] = 0.
    elif mode=="reverse":
        z[24] = (.44-e.bars[idx][1])*3.
    elif mode=="gate-only":
        z[23:] = 0.
    return z


def integrate(path,key,mode):
    assert key in BLOCK
    if mode in ORIGINAL:
        e = Lesson(record=True)
        e.begin(mode,key)
    else:
        e = scene(mode,key)
    act = actor(path)
    readings,commands = [],[]
    shown = 0
    while not e.stop:
        z = e.obs() if mode in ORIGINAL else input_at(e,mode,shown)
        u = act(z)
        readings.append(z)
        commands.append(u)
        shown += int(z[22])
        e.advance(u)
        gate(e)
    obs = np.asarray(readings)
    action = np.asarray(commands)
    assert np.isfinite(obs).all() and np.isfinite(action).all() and np.max(np.abs(action))<=1.
    if mode in ORIGINAL:
        verdict,_ = adjudicate(e)
        stop = verdict["stop"]
    else:
        q = e.trace[:e.stop+1]
        fallen = first((q[:,1]<=.8)|(q[:,1]>=2.)|(abs(q[:,2])>=1.))
        stop = e.stop if fallen<0 else fallen
        verdict = dict(stop=stop,fall=fallen)
    q = e.trace[:stop+1].copy()
    assert np.isfinite(q).all()
    fall = verdict["fall"]
    ticks = np.arange(len(q))
    def reached(x):
        return first((q[:,0]>=x) & (ticks!=fall) & (ticks<=4000))
    r16,r24 = reached(16),reached(24)
    fell = fall>=0
    reason = "none"
    if fell:
        reason = "tilt" if abs(q[-1,2])>=1. else "low" if q[-1,1]<=.8 else "high"
    when = first(obs[:,22]>0)
    air = geometry(q)[1]>=.015
    edges = np.diff(np.r_[0,air,0].astype(int))
    stretches = np.flatnonzero(edges<0)-np.flatnonzero(edges>0)
    row = dict(key=key,mode=mode,stop=stop,fall=fall,cause=reason,metres=q[-1,0],furthest=q[:,0].max(),
               pitch=q[-1,2],height=q[-1,1],peak=q[:,1].max(),moves=len(action),
               first=when,cue_n=shown,at16=r16,at24=r24,reach16=int(r16>=0),reach24=int(r24>=0),
               flat_pass=int(stop==4000 and not fell and q[-1,0]>=16) if mode not in ("race","stride") else "",
               hit=verdict.get("hit",-1) if mode in ORIGINAL else min((t for _,t in e.contacts),default=-1),
               native=verdict.get("success",""),status=verdict.get("status",""),
               airborne_ms=int(air.sum()*2),longest_ms=int(max(stretches,default=0)*2),
               poses=digest(q),inputs=digest(obs),actions=digest(action),weights=identity(path))
    return Tape(row,q,obs,action,e.bars)


def audit_native(path,key,mode,tape):
    result,_,ref = trial(path,mode,key)
    np.testing.assert_array_equal(tape.poses,ref.trace[:result["stop"]+1])
    for k in ("stop","fall","hit","status"):
        assert result[k]==tape.row[k]
    assert result["success"]==tape.row["native"]
    if mode=="run":
        assert tape.row["native"]==tape.row["flat_pass"]


def margin(tape,key):
    body = geometry(tape.poses)[0]
    return [float(distance(body,RADII,x,h).min()) for x,h in layout("race",key)]


def same_prefix(a,b,tick):
    assert tick>=0 and tick<min(len(a.poses),len(b.poses))
    np.testing.assert_array_equal(a.poses[:tick+1],b.poses[:tick+1])
    np.testing.assert_array_equal(a.actions[:tick//4],b.actions[:tick//4])


def matched(case):
    for clock in ("8","12"):
        a,b = (case[k+clock] for k in ("flat","cue"))
        first_cue = b.row["first"]
        if first_cue>=0 and 4*first_cue<=b.row["stop"]:
            same_prefix(a,b,4*first_cue)
            np.testing.assert_array_equal(a.obs[first_cue,:22],b.obs[first_cue,:22])
        else:
            np.testing.assert_array_equal(a.poses,b.poses)
    for tag in ("flat","cue"):
        a,b = (case[tag+k] for k in ("8","12"))
        same_prefix(a,b,4)
        np.testing.assert_array_equal(a.obs[0],b.obs[0])
        assert np.array_equal(np.flatnonzero(a.obs[1]!=b.obs[1]),[17])
    if "solid" in case:
        r,w = case["solid"],case["cue12"]
        impact = r.row["hit"]
        end = min(r.row["stop"],w.row["stop"],impact-1 if impact>=0 else 4000)
        same_prefix(r,w,end)
        if impact<0:
            np.testing.assert_array_equal(r.poses,w.poses)
    if "run" in case:
        np.testing.assert_array_equal(case["flat8"].poses,case["run"].poses)
        for native,other in (("race","solid"),("stride","cue12")):
            a,b = case[native],case[other]
            same_prefix(a,b,min(a.row["stop"],b.row["stop"]))
