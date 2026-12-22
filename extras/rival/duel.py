"""Audience against a live PPO timing rival. Neither lane reads a table of outcomes."""
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
import json
from secrets import choice

import numpy as np

from rival import archive, game as g, track as t

KEYS = range(374014,375000)
NATIVE = 4
END = t.END*NATIVE
INTERVAL = 10   # 20 ms per presentation frame
TIMES = t.TIMES*NATIVE
DEFAULT = KEYS.start


@dataclass(frozen=True)
class Card:
    runner: str = "leg"
    seed: int = g.SEEDS[0]
    key: int = DEFAULT

    def __post_init__(self):
        if self.runner not in t.RUNNERS or type(self.seed) is not int or self.seed not in g.SEEDS:
            raise ValueError("Choose a trained opponent and a compatible runner")
        if type(self.key) is not int or self.key not in KEYS:
            raise ValueError("Only unreserved classroom starts are allowed")

    @property
    def name(self):
        return t.entrant(self.runner)["name"]


@lru_cache(None)
def rule(seed):
    return archive.rule(seed)


def next_slot(tick):
    if not 0<=tick<=TIMES[-1]:
        raise ValueError("The call deadline is 9 s")
    return int(np.searchsorted(TIMES,tick,side="left"))


class Lane:
    def __init__(self,card,computer):
        self.body,self.drive = t.lane(card.runner)
        self.obs,_ = self.body.reset(options=dict(key=card.key,event="earth"))
        self.actor = rule(card.seed) if computer else None
        self.sensor = t.FootSensor(self.body.model) if computer else None
        self.track = []
        self.out = self.j = None
        self.slot = 0
        self.poses = np.empty((END+1,len(self.body.data.qpos)))
        self.poses[0] = self.body.data.qpos
        self.path = np.zeros(t.END+1)
        self.path[0] = self.body.x
        self.actions = np.empty((t.END,6),np.float32)
        self.motor = np.empty((t.END,6))
        self.body.tap = self.read
        self.last = 0

    def read(self,e,_):
        self.last += 1
        self.poses[self.last] = e.data.qpos

    def decision(self,target):
        j = self.slot
        if j==t.COUNT-1:
            return True
        if self.actor is None:
            return j==target
        x = np.zeros(g.WIDTH,np.float32)
        x[j] = 1.
        x[-7:] = t.sense(self.body,self.sensor)
        selected = bool(self.actor(x))
        self.track.append([int(j),x[-7:].tolist(),selected])
        return selected

    def advance(self,tick,target):
        e = self.body
        while self.last<tick and self.out is None:
            k = e.t
            if self.j is None and k==t.TIMES[self.slot]:
                if self.decision(target):
                    self.j = self.slot
                    a = k+t.DELAY
                    e.plan = ((0,0),(a,3),(a+t.DURATION,0))
                    e.schedule = dict(e.plan)
                    self.obs = e.obs()
                else:
                    self.slot += 1
            u = self.drive(self.obs)
            self.actions[k] = u
            self.obs,_,done,_,_ = e.step(u)
            self.path[e.t] = e.x
            self.motor[k] = e.data.ctrl
            assert self.last==NATIVE*e.t
            if done:
                self.out = self.last
                self.path[e.t:] = e.x

    @property
    def when(self):
        return END+1 if self.j is None else int(TIMES[self.j])

    def record(self):
        if self.out is None:
            raise RuntimeError("Still playing")
        n = self.body.t
        j = t.COUNT-1 if self.j is None else self.j
        a = int(t.TIMES[j])+t.DELAY
        b = a+t.DURATION
        u = self.actions[:n].astype(float)
        u[a:b,3:] *= .35
        np.testing.assert_array_equal(u,self.motor[:n])
        assert 0<=b<b+2*t.HZ<=t.END
        return dict(assigned=j,announced=self.j is not None,steps=n,weak=max(0,min(n,b)-a),
                    metres=self.body.x,survived=not self.body.fallen,
                    recovery=self.path[b+2*t.HZ]-self.path[b],readings=self.track,
                    commands=sha256(self.actions[:n].tobytes()).hexdigest(),
                    motors=sha256(u.tobytes()).hexdigest(),
                    trace=sha256(self.poses[4:self.last+1:4].tobytes()).hexdigest(),
                    full=sha256(self.poses[:self.last+1].tobytes()).hexdigest())


class Match:
    """Both bodies advance independently. A request is binding at the first unused grid time."""
    def __init__(self,card):
        self.card = card
        self.lanes = [Lane(card,bot) for bot in (False,True)]
        self.tick = 0
        self.done = False
        self.pressed = None
        self.target = t.COUNT-1
        a,b = self.lanes
        for name in ("qpos","qvel"):
            np.testing.assert_array_equal(getattr(a.body.data,name),getattr(b.body.data,name))

    @property
    def can_act(self):
        return self.pressed is None and self.tick<=TIMES[-1] and self.lanes[0].out is None

    def announce(self):
        if not self.can_act:
            return False
        self.pressed = self.tick
        self.target = next_slot(self.tick)
        assert self.target>=self.lanes[0].slot
        return True

    def advance(self,tick):
        if tick<self.tick or tick>END:
            raise ValueError("Time must advance within the heat")
        if self.done:
            return
        for lane in self.lanes:
            lane.advance(tick,self.target)
        self.tick = tick
        if all(l.out is not None and l.out<=tick for l in self.lanes):
            self.tick = max(l.out for l in self.lanes)
            self.done = True

    def record(self):
        if not self.done:
            raise ValueError("Wait for both lanes")
        a,b = self.lanes
        through = min(a.when,b.when,a.last,b.last)
        np.testing.assert_array_equal(a.poses[:through+1],b.poses[:through+1])
        scores = [lane.record() for lane in self.lanes]
        x,y = [row["metres"] for row in scores]
        return dict(version="timing-live-1",card=asdict(self.card),pressed=self.pressed,target=self.target,
                    athlete=t.entrant(self.card.runner)["sha256"],xml=t.sha(t.WALK_XML),
                    actors=t.sha(archive.ARCHIVE/"actors.npz"),clock=t.sha(archive.EVIDENCE/"selection.json"),
                    lanes=scores,winner=("audience" if x<y else "ppo" if y<x else "tie"))


def repeat(data):
    card = Card(**data["card"])
    match = Match(card)
    tick = data["pressed"]
    if tick is not None:
        if type(tick) is not int or tick%INTERVAL or not 0<=tick<=TIMES[-1]:
            raise ValueError("Impossible button time")
        match.advance(tick)
        if not match.announce():
            raise ValueError("Late button press")
    match.advance(END)
    if json.dumps(match.record(),sort_keys=True)!=json.dumps(data,sort_keys=True):
        raise ValueError("A command, timing, pose or outcome did not reproduce")
    return match


class Desk:
    notice = 0.
    slow = False
    close = False
    pair = None
    doc = {"applied":0}
    error = ""

    def __init__(self,card,dest):
        self.card = card
        self.dest = dest
        self.screen = "home"

    @property
    def ms(self):
        return self.now*2

    def start(self):
        self.match = Match(self.card)
        self.timer = 3.
        self.now = 0
        self.saved = None
        self.carry = 0.
        self.slow = False
        self.screen = "count"

    def score(self):
        self.result = self.match.record()
        self.screen = "results"
        try:
            self.dest.mkdir(parents=True,exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S-%fZ")
            target = self.dest/("duel-"+stamp+".json")
            with target.open("x") as f:
                json.dump(self.result,f,indent=2,allow_nan=False)
                f.write("\n")
            self.saved = target
        except OSError as ex:
            self.error = "Unable to write local receipt   /   "+str(ex)

    def act(self,action,key):
        if action=="key":
            self.key(key)

    def blur(self):
        if self.screen in ("count","live","replay"):
            self.paused,self.screen = self.screen,"paused"

    def key(self,k):
        if k=="escape":
            if self.screen=="home":
                self.close = True
            else:
                self.screen = "home"
            return
        if self.screen=="home":
            if k=="space":
                self.start()
            elif k in ("left","right"):
                j = (g.SEEDS.index(self.card.seed)+(1 if k=="right" else -1))%len(g.SEEDS)
                self.card = replace(self.card,seed=g.SEEDS[j])
            elif k=="c":
                self.card = replace(self.card,runner="all" if self.card.runner=="leg" else "leg")
            elif k=="d":
                self.card = replace(self.card,key=DEFAULT)
            elif k=="r":
                self.card = replace(self.card,key=choice([k for k in KEYS if k!=self.card.key]))
        elif self.screen=="paused":
            if k in ("p","space"):
                self.screen = self.paused
            elif k in ("left","right") and self.paused=="replay":
                self.now = max(0,min(self.match.tick,self.now+(1 if k=="right" else -1)))
                self.carry = 0.
        elif self.screen in ("count","live","replay"):
            if k=="p":
                self.blur()
            elif k=="space" and self.screen=="live":
                self.match.announce()
            elif k=="s" and self.screen=="replay":
                self.slow = not self.slow
            elif k in ("left","right") and self.screen=="replay":
                self.blur()
                self.key(k)
        elif self.screen=="results":
            if k in ("space","s"):
                self.slow = k=="s"
                self.now = 0
                self.carry = 0.
                self.screen = "replay"
            elif k=="r":
                self.start()
            elif k=="c":
                self.screen = "home"

    def tick(self,seconds):
        if self.screen=="count":
            self.timer -= seconds
            if self.timer<=0:
                self.screen = "live"
            return
        if self.screen not in ("live","replay"):
            return
        self.carry += seconds*(.25 if self.slow else 1.)
        while self.carry>=.02-1e-10:
            self.carry -= .02
            if self.screen=="live":
                self.match.advance(min(END,self.match.tick+INTERVAL))
                self.now = self.match.tick
                if self.match.done:
                    self.screen = "score"
                    break
            else:
                self.now = min(self.now+INTERVAL,self.match.tick)
                if self.now==self.match.tick:
                    self.screen = "results"
                    break
