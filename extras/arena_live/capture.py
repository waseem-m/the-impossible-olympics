"""Factor a race into independent, hash-checked MuJoCo lanes."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
from actors import actor
from extra_meet import CLASSROOM,Lane,Ticket,manifest
from measure import judge,sample_bars
from practice import command,sha
from running import Run,LEVELS,worlds,course

BASE = Path(__file__).resolve().parent
OUT = BASE.parent/"results/arena_live"
GAMES = {
    "earth":"Earth Dash", "moon":"Moon Bounce", "ice":"Butter Track",
    "leg":"Sleepy Leg", "mix":"The Medley", "hurdles":"High Hurdles",
    "pool":"Freestyle"
}
CAT = ("Blitz","Atlas","Jolt","Gauge","Vault")
BIPED = ("Stride I","Stride","Tempo","Switch","Leap","Spring","Orbit","Glide","Relay","Flux")
POOL = ("Point","Centre","Surge")
KEYS = (380001,380002)
SECONDS = 20


def runners(event):
    if event not in GAMES:
        raise ValueError("Unknown event")
    return POOL if event=="pool" else BIPED if event=="leg" else CAT+BIPED


@lru_cache(None)
def roster():
    stock = manifest()["runners"]
    entries = {}
    for ident,row in stock.items():
        if ident=="walkBase":
            continue  # Stride has the very same weights in both race menus.
        assert row["name"] not in entries
        entries[row["name"]] = row
    root = CLASSROOM.parent/"roster"
    for name in ("Atlas","Jolt","Stride I"):
        walker = name=="Stride I"
        file = "walker-1.pt" if walker else name+".pt"
        book = json.loads((root/("walker.json" if walker else "cats.json")).read_text())
        digest = book["hashes"][file if walker else name]
        assert sha(root/file)==digest
        entries[name] = dict(name=name,tag="Earlier Stride" if walker else
                              ("Static physics" if name=="Atlas" else "Switching physics"),
                              cfg=dict(task="physics" if walker else "cat",parent=True),
                              file="../roster/"+file,sha256=digest)
    assert stock["walkBase"]["sha256"]==entries["Stride"]["sha256"]
    assert set(entries)==set(CAT+BIPED+POOL)
    return entries


def description(name):
    spec = roster()[name]
    cfg = spec["cfg"]
    body = "cat" if name in CAT else "walk" if name in BIPED else "pool"
    sense = ("Centre of mass" if body=="pool" else "Hurdle sensor" if
             cfg["task"] in ("cat","walk") and not cfg.get("parent") else
             "2 s warning" if cfg.get("alert") else "Body only")
    if body=="cat" and cfg.get("parent"):
        sense = "Current physics"
    tag = dict(Orbit="Moon specialist",Relay="Leg specialist",Glide="Ice specialist",
               Flux="Medley specialist",**{"Stride I":"2.10M checkpoint"})
    return dict(body=body,tag=tag.get(name,spec["tag"]),sensor=sense,sha=spec["sha256"])


class Stadium(Run):
    """Keep each controller's native observation format. Choose the physical course separately."""
    def __init__(self,name,event):
        if name not in runners(event) or event=="pool":
            raise ValueError("Incompatible body and track")
        self.identity,self.event = name,event
        super().__init__(roster()[name]["cfg"],SECONDS)

    def _load(self,x0):
        self.bars = course(self.key,SECONDS,"high") if self.event=="hurdles" else ()
        super()._load(x0)

    def obs(self):
        z = super().obs()
        # A cat has three original gauges even in the obstacle controller.
        # The official obstacle course always has Earth physics.
        if self.cat and self.w:
            assert self.w in (1,2)
            z[16+self.w] = LEVELS[self.w]-1.
        return z

    def start(self,key):
        if self.model is not None:
            raise RuntimeError("Create a fresh lane for every exhibition")
        change = self.event if self.event!="hurdles" else "earth"
        self.reset(options=dict(key=key,event=change,height="high"))
        self.plan = worlds(change,self.limit)
        self.schedule = dict(self.plan)
        self.collect = True
        assert all(abs(k*self.dt-round(k*self.dt))<1e-8 for k,_ in self.plan)
        return self.obs()


@dataclass
class Tape:
    name: str
    event: str
    key: int
    e: object
    q: np.ndarray
    distance: np.ndarray
    bars: list
    initial: str
    digest: str
    valid: bool

    @property
    def dt(self):
        return self.e.model.opt.timestep

    @property
    def outcome(self):
        pool = self.event=="pool"
        return dict(name=self.name,game=self.event,key=self.key,valid=self.valid,
                    metres=float(self.distance[-1]),stop=round((len(self.q)-1)*self.dt,5),
                    fall=bool(not pool and self.e.fallen),jumps=sum(r["jump"] for r in self.bars),
                    hits=sum(r["hit"]>=0 for r in self.bars),initial=self.initial,
                    trace=self.digest,policy=roster()[self.name]["sha256"])


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def capture(job):
    event,name,key = job
    if type(key) is not int or not 0<=key<=99999999:
        raise ValueError("The race ID must be an integer from 0 to 99999999")
    if name not in runners(event):
        raise ValueError("Incompatible lane")
    row = roster()[name]
    if event=="pool":
        lane = Lane(Ticket("pool",key),row,0)
        start = digest(lane.d.qpos,lane.d.qvel)
        while not lane.done:
            lane.sample(0)
        q = np.asarray(lane.q)
        x = np.asarray(lane.xy)[:,0]
        assert abs(x[-1]-lane.e.x)<1e-9
        return Tape(name,event,key,lane.e,q,x,[],start,digest(q,x),True)
    e = Stadium(name,event)
    obs = e.start(key)
    policy = command(actor(CLASSROOM/row["file"]),row["cfg"])
    start = digest(e.data.qpos,e.data.qvel)
    raw = [e.data.qpos.copy()]
    e.tap = lambda env,_: raw.append(env.data.qpos.copy())
    done = False
    while not done:
        obs,_,done,_,_ = e.step(policy(obs))
    q = np.asarray(raw)
    assert len(q)==1+e.t*e.skip and np.isfinite(q).all()
    x = q[:,0]-e.x0
    bars = judge(e,q,*sample_bars(e,q)) if e.bars else []
    legal = not e.fallen and all(b["jump"] for b in bars)
    assert bool(bars)==(event=="hurdles") and abs(e.x-x[-1])<1e-10
    return Tape(name,event,key,e,q,x,bars,start,digest(q,x),legal)


def places(rows):
    if not rows or len({(r["game"],r["key"]) for r in rows})!=1:
        raise ValueError("Each entrant needs the same race")
    # Distances share a millimetre finish resolution. No winner if all lanes fail.
    score = lambda r: int(np.floor(r["metres"]*1000+.5))
    best = max((score(r) for r in rows if r["valid"]),default=None)
    return [r["name"] for r in rows if r["valid"] and score(r)==best]
