"""Can a frozen actor discover a third-bar correction from its own alternative launches?"""
from copy import copy
from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np

from teacher import last_bar as b, relay as r

WIDTH = 15  # motor decisions
GAPS = (1.8, 1.1)
OPTIONS = ((0., -1, 0.), *product(GAPS, range(6), (-.45, .45)))
assert len(OPTIONS) == 25
BINS = np.arange(14, dtype=float)*.4 - 1.6


def range_m(x):
    v = x[18:32]
    total = float(v.sum())
    if total == 0.:
        return None
    return float(v @ BINS) / total


@dataclass
class Gate:
    seen: int = 0
    active: bool = False

    def matches(self, x):
        gap = range_m(x)
        visible = gap is not None
        self.seen += int(visible and not self.active)
        self.active = visible
        return self.seen == 3 and self.active and gap <= GAPS[0]


@dataclass
class Offset:
    choice: int
    age: int = -1

    def __call__(self, x):
        action = b.old_action("960", x)
        if self.choice == 0:
            return action
        distance, joint, delta = OPTIONS[self.choice]
        if self.age == -1:
            gap = range_m(x)
            if gap is None or gap > distance:
                return action
            self.age = 0
        if self.age < WIDTH:
            self.age += 1
            action[joint] = min(1., max(-1., float(action[joint])+delta))
        return action


class Athlete:
    """Single call to a decision rule on the current observation. No access to the lane."""
    def __init__(self, rule):
        self.rule, self.gate = rule, Gate()
        self.tick, self.choice, self.t, self.adjust = -1, 0, 0, None

    def __call__(self, x):
        if self.adjust is None and self.gate.matches(x):
            self.choice = int(self.rule(x.copy()))
            assert 0 <= self.choice < len(OPTIONS)
            self.adjust = Offset(self.choice)
            self.tick = self.t
        self.t += 1
        return b.old_action("960", x) if self.adjust is None else self.adjust(x)


def before(key, skill):
    env = r.Lesson(record=True, version=2)
    env.begin(skill, key)
    see = r.visitors.sensor(env, r.card()["cfg"], 12)
    gate, commands = Gate(), []
    while not env.stop:
        x = see.obs()
        if gate.matches(x):
            assert see.next==2
            assert abs(range_m(x) - (see.bars[2][0]-see.x)) < 2.e-6
            return env, see, commands, x
        commands.append(b.old_action("960", x))
        r.visitors.move(env, see, commands[-1])
    return env, see, commands, None


def fork(env, sensor):
    """Own all changing state, including solver warm-start, contacts and elapsed time."""
    e, s = copy(env), copy(sensor)
    for key in ("data", "view", "contacts", "hits", "passages", "impacts", "trace"):
        setattr(e, key, copy(getattr(env, key)))
    s.data, s.view = e.data, e.view
    s.passages, s.passed = copy(sensor.passages), copy(sensor.passed)
    assert not np.shares_memory(e.data.qpos, env.data.qpos)
    assert not np.shares_memory(e.trace, env.trace)
    return e, s


def suffix(start, choice):
    original, watch, opening, arrival = start
    env, see = fork(original, watch)
    commands = opening.copy()
    offset = Offset(choice)
    if arrival is not None:
        np.testing.assert_array_equal(arrival, see.obs())
    on, changed = -1, 0
    while not env.stop:
        x = see.obs()
        pending = offset.age < 0
        u = offset(x)
        if pending and offset.age >= 0:
            on = env.t
        if on >= 0 and env.t < on+WIDTH:
            changed += int(not np.array_equal(u, b.old_action("960", x)))
        commands.append(u)
        r.visitors.move(env, see, u)
    row, bars = r.adjudicate(env)
    q = env.trace[:row["stop"]+1]
    assert len(commands)==env.t and np.isfinite(q).all()
    state, mm = r.safety(env, q, bars) if row["success"] else ("", "")
    row.update(steps=env.t, sweep=state, mm=mm, trace=r.digest(q),
               actions=r.digest(np.asarray(commands)))
    return row, q, dict(on=on, changed=changed)


@lru_cache(None)
def practice():
    return {(x["skill"], int(x["key"])): x for x in r.rows(b.DEST/"attempts.csv")
            if x["method"] == "960"}


def check(row, q, choice, tick):
    policy = Athlete(lambda _: choice)
    reference, (trace, _, _) = r.race(row["key"], row["skill"], policy, record=True)
    assert policy.tick == tick and policy.choice == (choice if tick >= 0 else 0)
    assert row == reference, [k for k in row if row[k] != reference[k]]
    np.testing.assert_array_equal(q, trace)
    return reference["steps"]


def branches(skill, key, first, previous=False):
    start = before(key, skill)
    env, _, opening, x = start
    tick = -1 if x is None else env.t
    assert len(opening) == env.t
    commands = len(opening)
    audits = 0
    results = []
    for j in range(len(OPTIONS)):
        if j==0 or x is not None:
            row, q, details = suffix(start, j)
            commands += row["steps"] - len(opening)
            length = 0 if tick < 0 else 4*tick+1
            np.testing.assert_array_equal(q[:length], env.trace[:length])
        if j==0 and previous:
            old = practice()[skill, key]
            for k in ("hit", "actions", "success", "prefix", "stop", "trace"):
                assert old[k] == str(row[k])
        replay = check(row, q, j, tick) if first else 0
        audits += replay
        results.append(dict(choice=j, tick=tick, **details, **row, recheck=replay))
    return results, x if x is not None else np.zeros(413, np.float32), commands, audits
