"""Interactive equivalents of the corrected fixed_race.sim loops.

One native action per step. Only the presenter requests changes. No scoring
queues, optimizer, future actions or playback data enter the live simulation.
"""

from types import SimpleNamespace
from unittest.mock import patch

import mujoco as mj
import numpy as np
from academy import exam
from fixed_race import courses, lengths, sim
from population.scoring import course
from running import compile_track

from .body import Skeleton


def ticket(body, sport, length, tier, index, edit=None):
    if type(index) is not int or type(length) is not int:
        raise ValueError("Invalid exhibition index or length")
    if edit is not None and not all(np.isfinite(v) for row in edit for v in row):
        raise ValueError("Use finite course parameters")
    if sport != "running" or edit is None:
        return course(body, sport, length, tier, index, edit)

    # Only live exhibitions allow a zone to touch the start or finish. Keep
    # event, start, distance and deadline selection in the registered generator.
    c = course(body, sport, length, tier, index)
    if not isinstance(edit, list) or len(edit) > 8:
        raise ValueError("Use up to eight zones")
    line, previous = c["line"], 0
    for start, end, law, factor in edit:
        if not previous <= start < end <= line or end - start < 0.05 * line:
            raise ValueError(f"Keep zones in order within 0–{line} m, each at least {line * 0.05:g} m long")
        if type(law) is not int or law not in (1, 2, 3):
            raise ValueError("Unknown law")
        minimum = courses.EXTREME[law - 1]
        if not minimum <= factor <= 1:
            raise ValueError(f"Use a factor between {minimum:g} and 1 for this effect")
        previous = end
    return dict(c, tier="custom", zones=edit)


def zones(c):
    line = c["line"]
    if c["tier"] == "custom":
        return [courses.Section(a / line, b / line, j, f) for a, b, j, f in c["zones"]]
    n = line // lengths.PRIMARY[c["body"], "running"].line
    return lengths.running(c["key"], c["tier"], False, None, None, n)


def controller(record):
    if record.get("mode") in ("partner", "shared"):
        from arena_runtime.registry import Registry

        entry = Registry()[record["name"]]
        if entry.digest != record["checksum"] or entry.mode != record["mode"]:
            raise ValueError("Changed leg policy")
        return entry.load()
    act = sim.load(record)
    n = record.get("legacy_clock")
    if not n:
        return act
    tick = 0

    def predict(obs):
        nonlocal tick
        if len(obs) != (21 if record["body"] == "cat" else 18):
            raise ValueError("Unexpected observation width for a classic controller")
        obs = obs.copy()
        obs[-1] = (n - min(tick, n)) / n
        tick += 1
        return act(obs)

    return predict


class Lane:
    result = None
    streak = 0
    law = 0
    progress = 0

    def __init__(self, record, c):
        self.record, self.course = record, c
        self.act = controller(record)
        self.cat = record["body"] == "cat"
        self.fall_detection = c.get("fall_detection", True)
        self.line = c["line"]
        self.tick = 0
        self.setup(c)
        self.dt = self.e.model.opt.timestep
        self.limit = round(c["cap"] / self.dt)
        if self.cat and self.fall_detection:
            self.detector = sim.FloorReader(self.e.model)
        self.q0 = self.e.data.qpos[0]
        self.skeleton = Skeleton(self.e.model, record["body"], self.q0)
        self.physics = sim.geometry_hash(self.e)
        self.trace = [self.e.data.qpos.copy()]

    def advance(self, ms):
        while not self.result and self.ms < ms:
            self.step()
            self.trace.append(self.e.data.qpos.copy())

    @property
    def ms(self):
        return round(1000 * self.tick * self.dt)

    def frame(self):
        q = self.e.data.qpos
        return dict(
            x=float(q[0] - self.q0),
            v=float(self.e.data.qvel[0]),
            pose=self.skeleton.pose(q),
            radii=self.skeleton.radius,
            ms=self.ms,
            result=self.result,
            law=self.law,
            passed=self.progress,
        )

    def close(self):
        self.e.close()


class Runner(Lane):
    override = None

    def setup(self, c):
        r = self.record
        self.residual = r.get("residual")
        if r["group"] == "post-tier1-earth":
            from refinement.evaluation import records

            parent = records(("length/usual0/4096",))["length/usual0/4096"]
            lane = sim.CorrectionLane(parent, parent["name"], arm="direct")
            self.residual = True
        elif self.residual:
            lane = sim.TimingLane(r["parent"], "Switch")
        else:
            lane = sim.Lane(r["body"])
        self.e = lane
        lane.reset(options={"key": c["key"], "tape": np.zeros(lane.n, dtype=np.int8)})
        self.sense = lane.obs if self.residual else sim.reader(r, lane, 20, running=True)[0]
        # Custom zones are already validated in metres. The research scaler
        # requires Earth margins and is only for generated courses.
        self.sections = (
            tuple(courses.Section(*row) for row in c["zones"])
            if c["tier"] == "custom"
            else courses.sections(zones(c), c["line"])
        )
        self.distances = [0.0]
        self.previous = None
        self.world()

    def world(self):
        e = self.e
        # A backwards step behind a start-line zone still uses that surface.
        i = courses.current(self.sections, max(0.0, e.x))
        pair = self.override or (
            (self.sections[i].law, self.sections[i].strength) if i >= 0 else (0, 1.0)
        )
        if pair == self.previous:
            return
        self.previous = pair
        j, f = pair
        self.law = e.w = j
        e.model.opt.gravity[2] = e.gravity * (f if j == 1 else 1.0)
        e.model.geom_friction[:, 0] = e.friction * (f if j == 2 else 1.0)
        e.drive[3, :] = 1.0
        e.drive[3, :3] = f if self.cat and j == 3 else 1.0
        if not self.cat and j == 3:
            e.drive[3, 3:] = f
        if j:
            e.gauges[j, j - 1] = f - 1

    def step(self):
        e = self.e
        d = e.data
        self.world()
        t = self.tick // e.skip
        e.t = min(t, e.n)
        u = np.asarray(self.act(self.sense())).clip(-1, 1)
        if self.residual:
            allowed = e.variant != "gated" or e.w or t < e.last_disturbance + 2 * e.hz + 1
            u = e.adjust(u) if allowed else e.nominal
            if e.w:
                e.last_disturbance = t
            e.previous[:] = e.drive[e.w] * u
        for _ in range(e.skip):
            self.world()
            d.ctrl[:] = e.drive[e.w] * u
            before, pitch = float(d.qpos[0]), float(d.qpos[2])
            mj.mj_step(e.model, d)
            self.tick += 1
            self.distances.append(e.x)
            fallen = False
            if self.fall_detection and self.cat:
                contact = sim.cat_contact(self.detector, d, before, pitch)
                self.streak = self.streak + 1 if contact else 0
                fallen = self.streak >= round(0.1 / self.dt)
            elif self.fall_detection:
                fallen = not (0.8 < d.qpos[1] < 2.0 and abs(d.qpos[2]) < 1.0)
            if fallen or e.x >= self.line or self.tick == self.limit:
                win = not fallen and e.x >= self.line
                end = sim.contact_onset(self.tick, self.streak) if fallen and self.cat else self.tick
                self.result = dict(
                    finish=win,
                    time=self.tick * self.dt if win else None,
                    metres=self.line if win else max(0.0, self.distances[end]),
                    failure=None
                    if win
                    else "fall"
                    if fallen
                    else sim.timeout_reason(self.distances, round(2 / self.dt)),
                )
                break


def practice_biped_verdict(e, extended):
    """Judge the entire exhibition. Academy's normal exam truncates at the first fall."""
    q = e.trace[: e.stop + 1]
    axes, gap, feet, edge = exam.geometry(q)
    e.passages = []
    contacts = []
    for j, (x, height) in enumerate(e.bars):
        crossing = exam.first(edge > x + 0.055)
        if crossing >= 0:
            e.passages.append((j, crossing))
        near = np.flatnonzero(abs(q[:, 0] - x) < 1.6)
        if len(near):
            distances = exam.distance(axes[near], exam.RADII, x, height)
            hit = exam.first(distances.min(axis=1) < -1e-9)
            if hit >= 0:
                contacts.append((j, int(near[hit])))
    # Keep physical contacts, clean flight and stable landing requirements.
    bars = exam.judge(e, q, gap, q[:, 1], feet.any(axis=1), contacts)
    prefix = next((i for i, bar in enumerate(bars) if not bar["jump"]), len(bars))
    finish = e.x >= e.line and prefix == len(bars)
    return dict(
        legal=finish,
        prefix=prefix,
        stop=e.stop,
        metres=round(e.x, 5) if extended else e.x,
        time=e.stop * e.model.opt.timestep if finish else None,
        hit=any(bar["hit"] >= 0 for bar in bars),
        fall=False,
        timeout=e.x < e.line,
    )


class Jumper(Lane):
    def setup(self, c):
        self.layout = tuple((float(x), int(h)) for x, h in c["bars"])
        body = c["body"]
        self.native = courses.NATIVE_CAP["hurdles", body]
        self.extended = self.line > courses.HURDLE_LINE[body]
        cfg = sim.card("vault" if self.cat else "spring")["cfg"]
        self.track = sim.Track(body, cfg)
        key = c["key"]
        if self.cat:
            if self.extended:
                self.track.e = sim.LongCatTrack(cfg)
            seed = int(np.random.SeedSequence([20261214, 28, key]).generate_state(1)[0])
            with (
                patch("running.course", return_value=tuple((x, h / 100) for x, h in self.layout)),
                patch("running.create", return_value=SimpleNamespace(seed=seed)),
            ):
                self.track.begin(key, self.layout)
        else:
            self.track.begin(key, self.layout)
        e = self.e = self.track.e
        if not self.cat:
            e.line = self.line
            e.substep_termination = self.fall_detection
        self.skip = 5 if self.cat else 4
        period = e.model.opt.timestep * self.skip
        self.physical = round(c["cap"] / period)
        self.clock = round(self.native / period)
        trace = np.empty((self.physical * self.skip + 1, 9))
        trace[0] = e.trace[0]
        e.trace = trace
        if self.cat:
            e.tap = self.tap
            e.stop_at_tap = True
        self.sense, self.sensor = sim.reader(self.record, e, self.native, running=False)

    def tap(self, e, tick):
        if e.stop:
            return
        q = e.data.qpos
        e.trace[tick] = q
        if self.fall_detection:
            prev = e.trace[tick - 1]
            self.streak = self.streak + 1 if sim.cat_contact(self.detector, e.data, prev[0], prev[2]) else 0
            if abs(q[2]) >= 1.35 or self.streak >= round(0.1 / self.dt):
                e.fall = tick
        if e.x >= self.line:
            e.line = tick
        if e.fall or e.line or e.hits or tick == self.physical * self.skip:
            e.stop = tick

    def rebuild(self, bars):
        # Never mutate a cached track. Static gates need a newly compiled BVH.
        e = self.e
        plan = tuple((x, h / 100.0) for x, h in bars)
        m = compile_track(self.cat, plan, e.x0 if self.cat else 0.0)
        state = mj.mjtState.mjSTATE_INTEGRATION
        z = np.empty(mj.mj_stateSize(e.model, state))
        mj.mj_getState(e.model, e.data, z, state)
        d = mj.MjData(m)
        mj.mj_setState(m, d, z, state)
        mj.mj_forward(m, d)
        mj.mj_setState(m, d, z, state)

        def commit():
            e.model, e.data, e.view, e.bars = m, d, mj.MjData(m), plan
            self.layout = self.track.plan = tuple(map(tuple, bars))
            if self.cat and self.fall_detection:
                self.detector = sim.FloorReader(m)
            old = self.sensor
            self.sense, self.sensor = sim.reader(self.record, e, self.native, running=False)
            if old is not None and self.sensor is not None:
                for k in ("next", "passages", "passed", "test_gate"):
                    setattr(self.sensor, k, getattr(old, k))
            self.skeleton = Skeleton(m, self.record["body"], self.q0)

        return commit

    def step(self):
        e = self.e
        t = e.t
        e.t, e.limit = min(t, self.clock), self.clock
        u = self.act(self.sense())
        e.t, e.limit = t, self.physical
        if self.cat:
            e.step(u)
        elif self.sensor is not None and self.sensor.track:
            sim.visitors.move(e, self.sensor, u)
        else:
            e.advance(u)
        if not self.cat:
            # With substep falls off, Lesson still stops on a command-end fall.
            # All four samples were recorded. Keep finish and timeout stops.
            if not self.fall_detection and e.fallen and e.x < self.line and e.t < self.physical:
                e.stop = 0
            sim.handoff(e, self.record["view"])
        self.tick = e.stop or e.t * self.skip
        self.progress = sum(e.x > x + 0.055 for x, h in self.layout)
        if e.stop:
            if not self.fall_detection and not self.cat:
                v = practice_biped_verdict(e, self.extended)
            elif self.extended:
                v = sim.long_verdict(self.track, self.physical, self.skip)
            else:
                v = self.track.verdict()
            xs = e.trace[: v["stop"] + 1, 0] - e.trace[0, 0]
            win = bool(v["legal"])
            why = (
                "contact"
                if v["hit"]
                else "fall"
                if v["fall"]
                else sim.timeout_reason(xs, round(2 / self.dt))
                if v["timeout"]
                else "missed_clearance"
            )
            self.result = dict(
                finish=win,
                time=v["time"],
                metres=v["metres"],
                prefix=v["prefix"],
                failure=None if win else why,
            )

    def close(self):
        if self.cat:
            self.e.tap = None
        self.e.close()
