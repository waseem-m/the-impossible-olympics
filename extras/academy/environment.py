"""The Olympic Academy. Walker2D lessons with the existing 2 ms RK4 body."""
from functools import lru_cache
from itertools import permutations
from pathlib import Path
import math
import gymnasium as gym
import mujoco as mj
import numpy as np
from running import compile_track, WALK_GEOMS

HOME = Path(__file__).resolve().parent
OUT = HOME.parent/"results/academy"
DT = .008
STILL = ("stand", "recover", "up")
LESSONS = (*STILL, "run", "stride", "low", "medium", "race")
EXAMS = ("stand", "recover", "run", "up", "stride", "low", "race")
ORDERS = list(permutations((.12, .22, .32)))
X = (6., 13., 20.)
N = 64


def layout(skill, key):
    if skill in STILL or skill in ("run", "endure"):
        return ()
    heights = ORDERS[key % 6]
    if skill == "tour":
        return tuple(zip((5.5, 13.5, 20.), (round(h+.03, 2) for h in heights)))
    if skill == "long":
        return tuple(zip(range(10, 71, 10), (*heights, *heights[::-1], .26)))
    if skill in ("low", "medium"):
        heights = tuple(round(h*(.33 if skill == "low" else .67), 2) for h in heights)
    elif skill not in ("race", "stride"):
        raise ValueError(skill)
    return tuple(zip(X, heights))


@lru_cache(maxsize=36)
def track(solid):
    return compile_track(False, solid, 0.)


def profile(skill):
    # The same command on flat ground, markers and solid courses.
    if skill == "long":
        return 3750, 80.
    if skill == "endure":
        return 2500, math.inf
    if skill in STILL:
        return 375, math.inf
    if skill == "run":
        return 1000, math.inf
    return 1500, 24.


def pulse(key):
    # A fixed external force at the torso, 80 ms. Both directions are possible.
    rng = np.random.default_rng([3880, key])
    return int(rng.integers(88, 139)), float(rng.uniform(90., 205.)) * (1 if key % 2 else -1)


def start_state(key):
    rng = np.random.default_rng([35112, key])
    q = rng.uniform(-.005, .005, 9)
    q[0] = 0.
    q[1] += 1.25
    return q, rng.uniform(-.005, .005, 9)


class Lesson(gym.Env):
    """One controller. A command and local range readings specify the current task."""
    cat = False
    x0 = 0.
    dt = DT

    def __init__(self, record=False, version=1):
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (N,), np.float32)
        self.action_space = gym.spaces.Box(-1., 1., (6,), np.float32)
        self.record = record
        if version not in (1,2):
            raise ValueError(version)
        self.version = version
        self.model = None

    def begin(self, skill, key, *, power=1., reading=None):
        self.skill, self.key, self.reading = skill, key, reading
        self.limit, self.line = profile(skill)
        self.bars = layout(skill, key)
        model = track(()) if skill == "stride" else track(self.bars)
        if model is not self.model:
            self.model = model
            self.data, self.view = mj.MjData(model), mj.MjData(model)
            self.ids = np.array([model.geom(n).id for n in WALK_GEOMS])
            self.fid = model.geom("floor").id
            self.feet = self.ids[[3, 6]]
            self.halves = model.geom_size[self.ids, 1]
            self.radii = model.geom_size[self.ids, 0]
            self.gates = {i:i-1 for i in range(1, self.ids[0])}
        d = self.data
        mj.mj_resetData(model, d)
        q, v = start_state(key)
        d.qpos[:], d.qvel[:] = q, v
        mj.mj_forward(model, d)
        self.static = skill in STILL
        self.jump = skill == "up"
        self.push_t, f = pulse(key) if skill == "recover" else (-100, 0.)
        self.force = f*power
        self.next = self.t = self.stop = 0
        self.max_x = self.best = 0.
        self.apex = 0.
        self.fallen = False
        self.contacts, self.passages, self.impacts = [], [], {}
        self.hits = set()
        self.last_pass = -2000
        self.pass_clean = 0
        self.lead = self.streak = self.supports = 0
        self.anchor = 0.
        if self.record:
            self.trace = np.empty((self.limit*4+1, 9))
            self.trace[0] = q
        return self.obs()

    @property
    def x(self):
        return float(self.data.qpos[0])

    def obs(self):
        q, v = self.data.qpos, self.data.qvel
        a = np.zeros(N, np.float32)
        a[0], a[1] = (q[1]-1.2)/.25, q[2]/.4
        a[2:8] = q[3:]/.65
        a[8:11] = v[0]/4., v[1]/2.5, v[2]/4.
        a[11:17] = v[3:]/9.
        a[17] = 1.-self.t/self.limit
        if self.static:
            a[18] = 1.
            a[19] = max(-2., min(self.x, 2.))
            if self.jump:
                a[20] = 1.
                a[21] = max(-1., min(1., (115-self.t)/50.))
            return a
        if self.next < len(self.bars):
            p, h = self.bars[self.next]
            gap = p-self.x
            if -1.8 < gap < 3.6:
                if self.reading is not None:
                    h = self.reading
                a[22:25] = (1., gap*.5, h*3.)
                # Local range and estimated time-to-bar features. No rollout or clock lookup.
                b = min(12.9999, (gap+1.8)*2.4)
                i = int(b)
                a[25+i:27+i] = (1-b+i, b-i)
                b = min(10.9999, max(0., 2.5+gap/max(1.5,v[0])*10.))
                i = int(b)
                a[39+i:41+i] = (1-b+i, b-i)
                a[51:63] = a[39:51]*a[9]
                a[63] = a[0]
        return a

    def geometry(self):
        # Current capsule endpoints. Never overwrite the integrator's warm start.
        d = self.view
        d.qpos[:] = self.data.qpos
        mj.mj_fwdPosition(self.model, d)
        ids = self.ids
        gap = float(np.min(d.geom_xpos[ids,2]-abs(d.geom_xmat[ids,8])*self.halves-self.radii))
        return gap

    def advance(self, action):
        d, m = self.data, self.model
        d.ctrl[:] = action
        if self.skill == "recover":
            d.xfrc_applied[1,0] = self.force if self.push_t <= self.t < self.push_t+10 else 0.
        old_x = self.x
        near = any(abs(old_x-p) < 2.1 for p,_ in self.bars)
        # Preserve the separately registered command-boundary Academy proxy.
        strict = getattr(self,"substep_termination",False)
        if strict and self.stop:
            raise RuntimeError("attempted command after race termination")
        if not strict and not self.record and not near and old_x < self.line-.5:
            mj.mj_step(m, d, nstep=4)
        else:
            for i in range(1, 5):
                mj.mj_step(m, d)
                tick = self.t*4+i
                if self.record:
                    self.trace[tick] = d.qpos
                if near and self.gates and d.ncon:
                    for c in range(d.ncon):
                        pair = d.contact[c].geom
                        b = self.gates.get(pair[0], self.gates.get(pair[1]))
                        if b is not None and b not in self.hits:
                            self.hits.add(b)
                            self.contacts.append((b, tick))
                if self.x >= self.line or (strict and not (
                        .8 < d.qpos[1] < 2. and abs(d.qpos[2]) < 1.)):
                    self.stop = tick
                    break
        self.t += 1
        self.fallen = not (.8 < d.qpos[1] < 2. and abs(d.qpos[2]) < 1.)
        if not self.stop and (self.fallen or self.t >= self.limit):
            self.stop = self.t*4
        return (self.x-old_x)/DT

    def alternate(self):
        """Approximate support feedback from the solver. Exam scores use recorded poses."""
        d = self.data
        right,left = self.feet
        r = l = False
        for j in range(d.ncon):
            a,b = d.contact[j].geom
            if a == self.fid or b == self.fid:
                other = b if a==self.fid else a
                r |= other==right
                l |= other==left
        lead = 0
        if r != l:
            diff = d.geom_xpos[right,0]-d.geom_xpos[left,0]
            lead = 1 if r and diff>.10 else (-1 if l and diff<-.10 else 0)
        self.streak = self.streak+lead if self.streak*lead>0 else lead
        if (self.fallen or abs(self.streak)<4 or self.lead==lead
                or (self.lead and self.x-self.anchor<.25)):
            return 0.
        self.supports += int(self.lead!=0)
        reward = 24. if self.lead else 0.
        self.lead,self.anchor = lead,self.x
        return reward

    def movement(self, speed):
        q, v = self.data.qpos, self.data.qvel
        # Use the same flat objective for run, markers and hurdles.
        r = 1.45+speed-1.35*q[2]**2-.3*(q[1]-1.2)**2
        if self.version==2:
            r += self.alternate()
            # Extra survival value after a crossing, including an imperfect landing.
            if self.t-self.last_pass<=90:
                r += 2.-min(2.,q[2]**2+.03*v[2]**2)
        j = self.next
        if j < len(self.bars):
            p, h = self.bars[j]
            g = p-self.x
            dx = max(0., self.x-self.max_x)
            self.max_x = max(self.max_x, self.x)
            if -1.8 < g < 2.4:
                low = max(0., self.geometry())
                rise = min(1., max(0., v[1]/2.5))
                opening = max(0., 1.-abs(g-1.1)/1.15)
                centre = max(0., 1.-abs(g-.10)/1.20)
                lift = min(1., low/(h+.10))
                r += dx*(100*opening*rise+480*centre*lift)
                self.apex = max(self.apex, centre*lift)
                if g < 0:
                    a, ids = self.view, self.ids
                    edge = np.min(a.geom_xpos[ids,0]-abs(a.geom_xmat[ids,2])*self.halves-self.radii)
                    if edge > p+.055:
                        self.passages.append((j, self.t*4))
                        self.next += 1
                        self.last_pass = self.t
                        if j not in self.hits and self.apex >= .45:
                            self.pass_clean += 1
                            r += 300.
                        self.apex = 0.
        if self.t-self.last_pass == 35 and not self.fallen and self.next-1 not in self.hits:
            r += 125.
        if self.stop and self.x >= self.line and not self.hits and self.pass_clean == len(self.bars):
            r += 250.
        return r

    def stationary(self):
        q, v = self.data.qpos, self.data.qvel
        stable = 1.7*math.exp(-3*q[2]**2-.5*v[0]**2-.25*v[1]**2-.04*v[2]**2)
        r = 1.+stable-min(2., 1.5*self.x**2)-q[2]**2
        if self.jump and 55 <= self.t <= 175:
            # Reward a single improvement in combined lift and torso height.
            gap = max(0., self.geometry())
            near = max(0., 1.-abs(self.t-115)/70.)
            reach = near*(.62*min(1., gap/.31)+.38*max(0., min(1., (q[1]-1.21)/.25)))
            r += 520.*max(0., reach-self.best)+2.*max(0., min(1., v[1]/2.3))*near
            if self.version==2:
                r += 3.*near*min(1.,max(0.,v[1]/2.3))
                r += 140.*max(0.,reach-self.best)
            self.best = max(self.best, reach)
        return r

    def step(self, action):
        old = len(self.hits)
        speed = self.advance(action)
        r = self.stationary() if self.static else self.movement(speed)
        r -= 80.*(len(self.hits)-old)+20.*self.fallen+.001*float(action@action)
        return self.obs(), float(.06*r), bool(self.stop), False, {}
