"""Live exhibition engine. No bank reads, outcome searches, training or network."""
from dataclasses import asdict, dataclass
from hashlib import sha256
from math import cos
import numpy as np
import mujoco as mj

from actors import actor
from meet import capsules
from tier1.common import EVENTS, HZ
from tier1.lane import Lane, schedule
from tier1.obstacles import Track, ordinary, courses, PANEL
from tier1.portable import FIRST, available, manifest, load
from tier1.rivals import Selector
from tier1.sprint import SINGLE, heat

ROLES = {
    "schools": ("running", ("T1", "T5", "T6")),
    "timing": ("running", ("parent", "random", "T8")),
    "jump": ("living", ("ordinary", "randomized", "adversarial")),
    "change": ("living", ("parent", "ordinary", "adversarial")),
    "teacher": ("sd1", ("early", "ppo", "kl")),
    "copy": ("sd1", ("late", "copy", "kl")),
}
SPECIAL = ("opponent", "A", "B", "C", "D", "E", "F")
ATTACKS = tuple("attack_"+s for s in SINGLE)


def contests(round_name):
    if round_name == "schools":
        return ("moon_ice", "ice_moon", *SINGLE, *EVENTS[:4])
    if round_name == "timing":
        return (*ATTACKS, *SINGLE, "moon_ice", "ice_moon", *EVENTS[:4])
    return (*PANEL, *SPECIAL) if ROLES[round_name][0] == "living" else PANEL


@dataclass(frozen=True)
class Ticket:
    body: str
    game: str
    event: str
    seed: int
    key: int = FIRST

    @property
    def running(self):
        return ROLES[self.game][0] == "running"

    @property
    def attack(self):
        return self.event in ATTACKS or self.event == "opponent"

    @property
    def end(self):
        return (20000 if self.running else (30000 if self.body == "cat" else 12000))

    def check(self):
        if not FIRST <= self.key < 70000000:
            raise ValueError("Choose a separate exhibition key between 69000001 and 69999999.")
        if self.body not in HZ or self.game not in ROLES or self.event not in contests(self.game):
            raise ValueError("Incompatible competition")
        study = ROLES[self.game][0]
        if study == "sd1" and self.body != "cat":
            raise ValueError("This comeback is a Cat comparison.")
        if self.seed not in available(study, self.body):
            raise ValueError("Unknown training block")
        if self.game == "timing" and manifest(study, self.body)[f"{self.seed}-choice"] is None:
            raise ValueError("This timing block did not pass the gate.")
        return self


def ticket(body, game, event=None, seed=None, key=FIRST):
    if body not in HZ or game not in ROLES or (ROLES[game][0] == "sd1" and body != "cat"):
        raise ValueError("Incompatible exhibition body and event")
    families = available(ROLES[game][0], body)
    if game == "timing":
        m = manifest("running", body)
        families = [s for s in families if m[f"{s}-choice"] is not None]
    if not families:
        raise ValueError("No eligible timing parents.")
    return Ticket(body, game, event or contests(game)[0], seed or families[0], key).check()


class Entrant:
    def __init__(self, ticket, file, rival=None):
        self.ticket, self.file, self.rule = ticket, file, rival
        self.act = actor(file.path)
        self.body, self.key, self.cat = ticket.body, ticket.key, ticket.body == "cat"
        self.dt = 10 if self.cat else 2
        self.skip = 5 if self.cat else 4
        self.period = self.dt*self.skip
        self.stop = None
        self.summary = None
        self.order = None
        self.switch = None
        self.reveal = None
        self.actions = sha256()
        self.override = []
        self.used = 0

    def connect(self, engine):
        self.engine, self.view = engine, mj.MjData(engine.model)
        self.ids = np.arange(engine.model.ngeom-(8 if self.cat else 7), engine.model.ngeom)
        assert engine.model.geom(self.ids[0]).name in ("torso", "torso_geom")
        self.origin = engine.x0

    def at(self, ms):
        return min(ms//self.dt, self.used) if self.stop is None else min(ms//self.dt, self.stop)

    def pos(self, ms):
        return float(self.q[self.at(ms), 0]-self.origin)

    def pose(self, ms):
        self.view.qpos[:] = self.q[self.at(ms)]
        mj.mj_fwdPosition(self.engine.model, self.view)
        return capsules(self.engine.model, self.view, self.ids, [0, 2], [self.origin, 0.])

    def velocity(self, ms):
        before = max(0, ms-300)
        return (self.pos(ms)-self.pos(before))*1000/max(1, ms-before)

    def finished(self, ms):
        return self.stop is not None and ms >= self.dt*self.stop

    def receipt(self):
        return dict(role=self.file.name, weights=self.file.digest, origin=self.origin,
                    actions=self.actions.hexdigest(), order=self.order, switch_ms=self.switch,
                    reveal_ms=self.reveal, manual=self.override,
                    poses=sha256(self.q[:self.stop+1].tobytes()).hexdigest(), outcome=self.summary)


class Runner(Entrant):
    def __init__(self, t, file, rival=None):
        super().__init__(t, file, rival)
        e = Lane(t.body)
        self.event = t.event.removeprefix("attack_")
        self.plan, _, _ = schedule(self.body, t.key, self.event)
        self.tape = self.plan.copy()
        if self.rule:
            self.tape.fill(0)
        self.o, _ = e.reset(options=dict(tape=self.tape, key=self.key))
        self.start = sha256(e.initial.tobytes()).hexdigest()
        self.connect(e)
        self.q = np.empty((e.n*e.skip+1, 9))
        self.q[0] = e.data.qpos
        self.credit = self.inverse = 0.

    def world(self, ms):
        return int(self.tape[min(ms//self.period, len(self.tape)-1)])

    def change(self, law):
        if self.rule or self.stop is not None:
            return
        e = self.engine
        assert law in (0, 1, 2, 3, None)
        self.tape[e.t:] = self.plan[e.t:] if law is None else law
        self.override.append([e.t*self.period, law])

    def advance(self, ms):
        e = self.engine
        while self.stop is None and self.used*self.dt < ms:
            if self.rule and self.switch is None and e.t in e.arrivals:
                j = e.arrivals[e.t]
                law = SINGLE.index(self.event)+1
                if j == 8 or self.rule(e.obs()[:17], law, j):
                    self.switch = e.t*self.period
                    self.tape[e.t:e.t+7*e.hz] = law
            if self.tape[e.t] != e.w:
                e.world(self.tape[e.t])
            u = self.act(e.obs())
            self.actions.update(u.tobytes())
            x = e.x
            # Split a held action into its native substeps for display. The
            # uninterrupted scorer below checks every boundary against nstep.
            e.data.ctrl[:] = e.drive[e.w]*u
            for _ in range(e.skip):
                mj.mj_step(e.model, e.data)
                self.used += 1
                self.q[self.used] = e.data.qpos
            e.t += 1
            state = e.data.qpos
            fallen = not self.cat and not (.8 < state[1] < 2. and abs(state[2]) < 1.)
            dx = e.x-x
            inverted = cos(state[2]) < 0
            self.credit += min(0., dx) if inverted else dx
            self.inverse += int(inverted)/e.hz
            if fallen or e.t == e.n:
                self.stop = self.used
                self.summary = dict(metres=e.x, survive=int(not fallen), time=e.t/e.hz,
                                    credited=self.credit, inverted=self.inverse, commands=e.t)

    def check(self):
        """Standard path or an independent native uninterrupted manual tape."""
        if self.override:
            e = Lane(self.body)
            o, _ = e.reset(options=dict(tape=self.tape, key=self.key))
            while True:
                o, _, end, _, _ = e.step(self.act(o))
                np.testing.assert_array_equal(self.q[e.t*self.skip], e.data.qpos)
                if end:
                    break
            assert self.used == e.t*self.skip
        else:
            r, poses, tape = heat(Lane(self.body), self.act, self.key, self.event,
                                  record=True, rival=self.rule)
            np.testing.assert_array_equal(poses, self.q[:self.used+1:self.skip])
            np.testing.assert_array_equal(tape[:r["commands"]], self.tape[:r["commands"]])
            for key, val in self.summary.items():
                assert abs(r[key]-val) <= 1e-10, (key, r[key], val)
            assert r["start"] == self.start


class Jumper(Entrant):
    def __init__(self, t, file, rival=None):
        super().__init__(t, file, rival)
        self.tr = Track(self.body, file.cfg)
        self.prefix = []
        if t.event in SPECIAL:
            self.choices = courses(self.body, manifest("living", self.body)["index"])
            self.order = 0 if rival else SPECIAL.index(t.event)-1
            self.plan = self.choices[self.order]
        else:
            self.plan = ordinary(self.body, t.key, t.event)
        self.tr.begin(t.key, self.plan)
        self.connect(self.tr.e)
        self.start = self.tr.initial
        self.q = self.engine.trace
        self.fall_tick = None

    def assign(self):
        # The only choice is an order. A fresh scene has exactly the same
        # invisible prefix, including observations, actions, velocity and pose.
        before = self.tr.entry
        self.reveal = self.engine.t*self.period
        self.order = self.rule(before[2])
        if self.order:
            prior = self.q[:self.engine.t*self.skip+1].copy()
            self.plan = self.choices[self.order]
            self.tr.begin(self.key, self.plan)
            for action in self.prefix:
                self.tr.advance(action)
            self.connect(self.tr.e)
            self.q = self.engine.trace
            assert before[3] == self.tr.entry[3]
            np.testing.assert_array_equal(prior, self.q[:len(prior)])

    def advance(self, ms):
        while self.stop is None and self.used*self.dt < ms:
            u = self.act(self.tr.o)
            self.actions.update(u.tobytes())
            if self.rule and self.reveal is None:
                self.prefix.append(u.copy())
            self.tr.advance(u)
            if self.rule and self.reveal is None and self.tr.entry is not None:
                self.assign()
            e = self.engine
            new = e.stop or e.t*self.skip
            if not self.cat and self.fall_tick is None:
                for j in range(self.used+1, new+1):
                    q = self.q[j]
                    if not (.8 < q[1] < 2. and abs(q[2]) < 1.):
                        self.fall_tick = j
                        break
            self.used = new
            if e.stop:
                self.summary = self.tr.verdict()
                self.stop = self.summary["stop"]
                if self.fall_tick is not None:
                    assert self.fall_tick == self.stop
                assert abs(self.pos(self.ticket.end)-self.summary["metres"]) < 1.e-9

    def at(self, ms):
        u = super().at(ms)
        return min(u, self.fall_tick) if self.fall_tick is not None else u

    def bars(self, ms):
        if self.rule and (self.reveal is None or ms < self.reveal):
            return ()
        return self.plan

    def hits(self, ms):
        if self.finished(ms):
            return {i for i, row in enumerate(self.tr.detail) if row["hit"] >= 0}
        return {i for i, t in self.engine.contacts if t <= self.at(ms)}

    def check(self):
        from tier1.obstacles import race
        r, track = race(self.body, self.file.path, self.file.cfg, self.key, self.plan,
                        check=True, record=True)
        assert r == self.summary
        np.testing.assert_array_equal(track.trace, self.q[:self.stop+1])


class Meet:
    def __init__(self, t):
        self.ticket = t.check()
        study, names = ROLES[t.game]
        rival = None
        self.rival = None
        if t.attack:
            self.rival = load(study, t.body, t.seed, "state" if t.running else "layout")
            rival = Selector(self.rival.path.parent)
        cls = Runner if t.running else Jumper
        self.lanes = [cls(t, load(study, t.body, t.seed, a), rival) for a in names]
        assert len({e.start for e in self.lanes}) == 1
        self.ms = 0
        self.end = t.end

    def advance(self, ms):
        assert ms >= self.ms
        ms = min(ms, self.end)
        for lane in self.lanes:
            lane.advance(ms)
        if not self.ticket.running and all(a.stop is not None for a in self.lanes):
            self.end = max(a.stop*a.dt for a in self.lanes)
        self.ms = min(ms, self.end)

    def change(self, law):
        if self.ticket.running and not self.ticket.attack:
            for e in self.lanes:
                e.change(law)

    def result(self):
        assert all(e.stop is not None for e in self.lanes)
        if self.ticket.running:
            scores = [e.summary["metres"] for e in self.lanes]
        else:
            scores = [-e.summary["time"] if e.summary["legal"] else -np.inf for e in self.lanes]
        return [i for i, x in enumerate(scores) if np.isfinite(x) and x == max(scores)]

    def certify(self):
        assert self.ms == self.end
        for e in self.lanes:
            e.check()
        data = dict(ticket=asdict(self.ticket), start=self.lanes[0].start, end_ms=self.end,
                    lanes=[e.receipt() for e in self.lanes], winners=self.result(),
                    rival=self.rival.digest if self.rival else None)
        return data
