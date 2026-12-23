"""One real-time-scale lane, shared by PPO, the rival, adjudication and the live player."""
from functools import lru_cache

import gymnasium as gym
import mujoco as mj
import numpy as np

from arena import rng
from pilots import Trial, reset_key
from race20 import Race20
from walk import CENTRE, SCALE
from tier1.common import EVENTS, FORK, GRID, HZ, LEVELS


@lru_cache(maxsize=36)
def school(body, arm, seed, window):
    """Equal physical opportunities at every decision, paired through each return."""
    hz = HZ[body]
    n = 20*hz
    start = rng(seed, window, 0).permutation([0, 0, 0, 1, 2, 3])
    tape = np.tile(start, (n, 1)).astype(np.int8)
    if arm == "T1":
        tape.fill(0)
    elif arm == "T5":
        pass
    elif arm == "T6":
        other = rng(seed, window, 21).permutation(np.flatnonzero(start))
        times = rng(seed, window, 22).choice(GRID, 3)
        for i, j, a in zip(np.flatnonzero(start == 0), other, times):
            tape[a*hz:(a+7)*hz, i] = start[j]
            tape[a*hz:(a+7)*hz, j] = 0
    else:
        raise ValueError(arm)
    tape.setflags(write=False)
    return tape


@lru_cache(maxsize=12)
def challenge(seed, window):
    """Two independent assignments per law. The opponent cannot choose the strength."""
    return (rng(seed, window, 41).permutation([1, 1, 2, 2, 3, 3]),
            rng(seed, window, 42).choice(GRID, 6))


def start_time(key):
    return int(np.random.default_rng([20261223, 72, key]).choice(GRID))


def schedule(body, key, event, onset=None):
    h = HZ[body]
    i = EVENTS.index(event)
    a = (start_time(key) if onset is None else onset)*h
    assert a in [t*h for t in GRID]
    b = a+7*h
    plan = np.zeros(20*h, np.int8)
    if i < 4:
        plan[:] = i
    elif i < 7:
        plan[a:b] = i-3
    else:
        split = a + (7*h+(key % 2))//2
        plan[a:split], plan[split:b] = (1, 2) if i == 7 else (2, 1)
    return plan, a, b


class Lane(gym.Env):
    """A fall ends a trajectory. During practice the next pose occupies the next slot."""
    def __init__(self, body, arm="T1", seed_id=0, lane=0, rival=None, first=0):
        self.body, self.hz, self.cat = body, HZ[body], body == "cat"
        self.n = 20*self.hz
        self.seed_id, self.lane, self.arm = seed_id, lane, arm
        self.rival = rival
        self.window, self.t = first-1, self.n
        self.training = True
        self.last = None
        self.native = Race20("Blitz", seed_id, lane) if self.cat else Trial("walker2d")
        self.model, self.data = self.native.model, self.native.data
        m = self.model
        self.gravity = float(m.opt.gravity[2])
        self.friction = m.geom_friction[:, 0].copy()
        self.skip = 5 if self.cat else 4
        assert m.opt.timestep*self.skip == 1/self.hz
        self.gauges = np.zeros((4, 3), np.float32)
        self.gauges[1:] = np.diag(np.array(LEVELS)-1)
        self.drive = np.ones((4, 6), float)
        names = tuple(m.actuator(i).name for i in range(6))
        if self.cat:
            assert names[:3] == ("bthigh", "bshin", "bfoot")
            self.drive[3, :3] = LEVELS[2]
            self.native.levels[1, 0], self.native.levels[2, 1], self.native.levels[3, 2] = LEVELS
        else:
            assert all("left" in m.joint(m.actuator_trnid[i, 0]).name for i in (3, 4, 5))
            self.drive[3, 3:] = LEVELS[2]
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (21,), dtype=np.float32)
        self.action_space = self.native.action_space
        assert self.action_space.shape == (6,)
        self.arrivals = {h*self.hz: i for i, h in enumerate(GRID)}

    @property
    def x(self):
        return float(self.data.qpos[0]-self.x0)

    def world(self, w):
        self.w = int(w)
        self.model.opt.gravity[2] = self.gravity*(LEVELS[0] if w == 1 else 1.)
        self.model.geom_friction[:, 0] = self.friction*(LEVELS[1] if w == 2 else 1.)

    def obs(self):
        d = self.data
        o = np.empty(21, np.float32)
        o[:8] = d.qpos[1:]
        if self.cat:
            o[8:17] = d.qvel
            o[8:10] /= 10
            o[10:17] /= 20
            o[17:20] = self.gauges[self.w]
            o[20] = (self.n-self.t)/self.n
        else:
            o[8:17] = d.qvel.clip(-10., 10.)
            o[17] = 1.-self.t/self.n
            o[:18] = (o[:18]-CENTRE)/SCALE
            o[18:21] = self.gauges[self.w]
        return o

    def _new_window(self):
        self.window += 1
        self.t = 0
        self.falls = 0
        self.fired = None
        self.first_fall = self.n
        self.attack = self.arm == "T8"
        self.counts = np.zeros(4, np.int64)
        if self.arm in FORK:
            laws, onsets = challenge(self.seed_id, self.window)
            self.law = int(laws[self.lane])
            self.tape = np.zeros(self.n, dtype=np.int8)
            if not self.attack:
                self.fire(int(onsets[self.lane])*self.hz)
        else:
            self.tape = school(self.body, self.arm, self.seed_id, self.window)[:, self.lane]

    def fire(self, a):
        assert a in self.arrivals and self.fired is None
        self.fired = a
        self.tape[a:a+7*self.hz] = self.law

    def consider(self):
        i = self.arrivals[self.t]
        if i == len(GRID)-1 or self.rival(self.obs()[:17], self.law, i):
            self.fire(self.t)

    def reset(self, *, seed=None, options=None):
        self.training = options is None
        if self.training:
            if self.t == self.n:
                self._new_window()
            # Same first poses as Race20. Post-fall poses matched by slot and lane.
            kind = 10+self.lane if self.t == 0 else 100+6*self.t+self.lane
            physical = int(rng(self.seed_id, self.window, kind).integers(2**32))
        else:
            self.t, self.attack = 0, False
            self.tape = np.asarray(options["tape"], np.int8)
            assert self.tape.shape == (self.n,) and 0 <= self.tape.min() and self.tape.max() <= 3
            key = int(options["key"])
            physical = key if self.cat else reset_key("walker2d", key)
        self.world(self.tape[self.t])
        if self.cat:
            self.native.reset(seed=physical, options={"tape": self.tape})
        else:
            self.native.reset(seed=physical)
        self.x0 = float(self.data.qpos[0])
        if self.t == 0:
            self.initial = np.r_[self.data.qpos, self.data.qvel]
        self.fallen = False
        return self.obs(), {}

    def integrate(self):
        mj.mj_step(self.model, self.data, nstep=self.skip)

    def step(self, u):
        assert not self.fallen and self.t < self.n
        d = self.data
        x = float(d.qpos[0])
        if self.training:
            self.counts[self.w] += 1
        d.ctrl[:] = self.drive[self.w]*u
        self.integrate()
        self.t += 1
        dx = float(d.qpos[0])-x
        r = dx
        if not self.cat:
            self.fallen = not (.8 < d.qpos[1] < 2. and -1. < d.qpos[2] < 1.)
            r = dx/.008 + float(not self.fallen) - .001*float(u@u)
        if self.training and self.fallen:
            self.falls += 1
            self.first_fall = min(self.first_fall, self.t)
            if self.attack and self.fired is None:
                self.fire(GRID[-1]*self.hz)
        if self.t == self.n:
            if self.training:
                assert np.array_equal(self.counts, np.bincount(self.tape, minlength=4))
                self.last = (self.initial, self.tape, self.counts, self.falls, self.first_fall)
        else:
            if self.attack and self.fired is None and self.t in self.arrivals:
                self.consider()
            if self.tape[self.t] != self.w:
                self.world(self.tape[self.t])
        return self.obs(), r, self.fallen or self.t == self.n, False, {}

    def close(self):
        self.native.close()
