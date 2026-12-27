"""Real solid hurdles with body-specific clocks, sensors, controls and examiners."""
from functools import lru_cache
from hashlib import sha256
from itertools import permutations
from types import FunctionType

import numpy as np
from academy.environment import Lesson
from academy.exam import adjudicate
from actors import actor
from clinic import visitors
from running import Run
from sprint80 import race as cats
from tier1.common import read, sha

TRIPLES = {"biped": ((12, 22, 32), (15, 25, 35), (10, 20, 30)),
           "cat": ((14, 26, 38), (16, 28, 40), (20, 32, 42))}
PANEL = ("ordinary", "height", "spacing", "both")
ENTRANT = {"cat": "vault", "biped": "spring"}
TRIGGER = {"cat": 4.8, "biped": 1.2}
INTERVAL = {"cat": .01, "biped": .002}
BARS = {"cat": 7, "biped": 3}


def card(name):
    return read(cats.HOME/"weights/spring.json") if name == "spring" else cats.BANK[name]


def source_actor(name):
    path = cats.HOME/"weights"/(name+".pt")
    assert sha(path) == card(name)["sha"]
    return path


def ordinary(body, key, panel="ordinary"):
    assert panel in PANEL
    higher = panel in ("height", "both")
    shift = (1 if key % 2 else -1) if panel in ("spacing", "both") else 0
    if body == "cat":
        heights = [12, 17, 22, 28, 33, 37, 41] if higher else [10, 14, 20, 26, 32, 38, 42]
        h = np.random.default_rng([32313, key]).permutation(heights)
        x = [10] + [10*i+(-1)**i*.35*shift for i in range(2, 7)]+[70]
    else:
        h = list(permutations((12, 22, 32)))[key % 6]
        h = [v+2*int(higher) for v in h]
        x = [6., 13.+.50*shift, 20.]
    return tuple((float(p), int(v)) for p, v in zip(x, h, strict=True))


@lru_cache(None)
def courses(body, index):
    """Six equally budgeted, legal orders, any one can be assigned to any start."""
    assert index in range(9)
    sign = (0, 1, -1)[index//3]
    triple = TRIPLES[body][index % 3]
    plans = []
    for a, b, c in permutations(triple):
        if body == "cat":
            x = [10, 20+.4*sign, 30, 40-.4*sign, 50, 60+.4*sign, 70]
            h = [a, 24, 26, b, 28, 26, c]
            assert min(np.diff(x)) >= 9.6-1e-8 and max(h) <= 42
            assert np.all(np.diff(np.flatnonzero(np.array(h) > 30)) >= 3)
        else:
            x, h = [6., 13.+.5*sign, 20.], [a, b, c]
            assert min(np.diff(x)) >= 6.5 and max(h) <= 35 and sum(v > 30 for v in h) <= 1
        plans.append(tuple(zip(x, h)))
    assert len(set(plans)) == 6 and len({tuple(sorted(h for _, h in g)) for g in plans}) == 1
    return tuple(plans)


@lru_cache(maxsize=128)
def _resetter(layout):
    # Same local name isolation as standard.venue. No mutation of a shared layout function.
    base = Lesson.begin
    bars = tuple((x, h/100) for x, h in layout)
    fn = FunctionType(base.__code__, dict(base.__globals__, layout=lambda *_: bars),
                      base.__name__, base.__defaults__, base.__closure__)
    fn.__kwdefaults__ = base.__kwdefaults__.copy()
    return fn


class CatTrack(cats.Lane):
    def __init__(self, cfg):
        Run.__init__(self, cfg, 20)
        self.limit = cats.D//5
        self.trace = np.empty((cats.D+1, 9))
        self.tap = self.record


class Track:
    """A single pose is shared between the acting sensor and the substep examiner."""
    def __init__(self, body, cfg):
        self.body, self.cfg, self.cat = body, cfg, body == "cat"
        self.e = CatTrack(cfg) if self.cat else Lesson(record=True, version=2)
        self.e.substep_termination = not self.cat

    def begin(self, key, plan):
        self.key, self.plan = key, plan
        self.entry = None
        self.before = sha256()
        if self.cat:
            self.o = self.e.start(key, [h for x, h in plan], positions=[x for x, h in plan])
            self.sensor = self.e
        else:
            _resetter(plan)(self.e, "race", key)
            self.sensor = visitors.sensor(self.e, self.cfg, 12)
            self.o = self.sensor.obs()
        assert self.o.shape == ((73,) if self.cat else (413,))
        assert tuple(self.e.bars) == tuple((x, h/100) for x, h in plan)
        assert self.e.model.opt.timestep == INTERVAL[self.body]
        for geom, j in self.e.gates.items():
            p, h = plan[j]
            m = self.e.model
            assert abs(m.geom_pos[geom, 0]-self.e.x0-p) < 1e-9
            assert abs(m.geom_size[geom, 2]*2-h/100) < 1e-9
            assert m.geom_contype[geom] and m.geom_conaffinity[geom]
        self.initial = sha256(np.r_[self.e.data.qpos, self.e.data.qvel].tobytes()).hexdigest()
        return self.o

    def advance(self, action):
        if self.entry is None:
            self.before.update(self.o.tobytes()+action.tobytes())
        if self.cat:
            self.o = self.e.step(action)[0]
        else:
            visitors.move(self.e, self.sensor, action)
            self.o = self.sensor.obs()
        if (self.entry is None and not self.e.stop and self.e.x >= TRIGGER[self.body]
                and self.e.x <= self.plan[0][0]-4.):
            self.before.update(self.o.tobytes()+self.e.data.qpos.tobytes()+self.e.data.qvel.tobytes())
            self.entry = self.e.t, float(self.e.x), self.o[:17].copy(), self.before.hexdigest()
        return self.o

    def verdict(self, check=False):
        e = self.e
        assert e.stop
        if self.cat:
            v = e.verdict()
            legal = int(v["time"] is not None)
            distance = float(e.trace[e.stop, 0]-e.x0)
            stop, prefix = e.stop, v["jumps"]
            fall, hit = int(e.fall is not None), int(any(r["hit"] >= 0 for r in e.detail))
            reason = v["reason"]
            if check:
                audit_cat(e)
            details = e.detail
        else:
            r, details = adjudicate(e)
            legal, prefix, stop = r["success"], r["prefix"], r["stop"]
            distance = float(e.trace[stop, 0])
            fall, hit = int(r["fall"] >= 0), int(r["hit"] >= 0)
            reason = r["status"]
            if check:
                from standard.judging import independently
                other = independently(e)
                assert all(other[k] == r[k] for k in ("stop", "fall", "success", "prefix"))
        assert not legal or (not hit and not fall and prefix == BARS[self.body])
        self.detail, self.trace = details, e.trace[:stop+1]
        assert np.isfinite(self.trace).all()
        tick = INTERVAL[self.body]
        return dict(legal=legal, prefix=int(prefix), metres=distance, time=stop*tick if legal else None,
                    fall=fall, hit=hit, timeout=int(reason == "timeout"), reason=reason, stop=int(stop),
                    commands=e.t, reached=int(self.entry is not None),
                    decision=self.entry[0] if self.entry else -1,
                    location=self.entry[1] if self.entry else None, start=self.initial,
                    approach=self.entry[3] if self.entry else self.before.hexdigest(),
                    trace=sha256(self.trace.tobytes()).hexdigest())


def audit_cat(e):
    """Independent support, passage, and reconstructed closest approach for counted jumps."""
    from geometry import axes, distance, verify_flight
    q = e.trace[:e.stop+1]
    p, r, _, dt = axes("cat", q)
    gap = (p[..., 1].min(axis=2)-r).min(axis=1)
    np.testing.assert_allclose(gap, e.samples[0], atol=1e-9)
    edge = (p[..., 0].min(axis=2)-r).min(axis=1)
    for bar in e.detail:
        if not bar["jump"]:
            continue
        verify_flight(gap, dt, bar)
        assert bar["check"] <= e.stop and e.samples[2][:bar["off"]].any()
        assert (edge > bar["x"]+.055-1e-9).any()
        close = np.abs(q[:, 0]-q[0, 0]-bar["x"]) < 2.5
        assert distance(p[close], r, bar["x"], bar["height"]).min() >= -1e-8


def race(body, path, cfg, key, plan, check=False, record=False):
    t = Track(body, cfg)
    t.begin(key, plan)
    act = actor(path)
    while not t.e.stop:
        t.advance(act(t.o))
    result = t.verdict(check)
    if record:
        return result, t
    return result


def menu(body, path, cfg, key, index, check=False):
    outcomes = []
    for j, plan in enumerate(courses(body, index)):
        result, e = race(body, path, cfg, key, plan, check=check, record=True)
        outcomes.append(dict(key=key, candidate=index, order=j, **result))
    assert len({(r["start"], r["decision"], r["approach"]) for r in outcomes}) == 1
    if e.entry is None:
        assert len({r["trace"] for r in outcomes}) == 1
    return outcomes, e.entry[2] if e.entry else np.zeros(17, np.float32)
