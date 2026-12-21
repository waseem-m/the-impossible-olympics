"""Real-time 24 m development exam. One call is one 8 ms motor decision.

The actor may receive the usual fraction of 12 s remaining, or (only in the
separate clock intervention) the fraction of 20 s remaining. Physics, terminal
conditions, contacts, the actual deadline and the judge are always identical.
"""

from hashlib import sha256

import numpy as np

from academy.environment import Lesson
from academy.exam import adjudicate

CONTROL = 4  # 2 ms samples per controller call
END = 6000  # 12 seconds
PER_FRAME = 10


def leaders(rows):
    times = [r["finish"] for r in rows if r["success"]]
    if not times:
        return []
    fastest = min(times)
    return [i for i, r in enumerate(rows, 1) if r["success"] and r["finish"] == fastest]


class Lane:
    def __init__(self, policy, key, clock=12):
        if clock not in (12, 20):
            raise ValueError("Use the normal or slow clock")
        self.clock = clock
        self.policy = policy
        self.body = e = Lesson(record=True)
        self.obs = e.begin("race", key)
        assert e.line == 24 and e.limit * CONTROL == END
        self.initial = np.concatenate((e.data.qpos, e.data.qvel))
        self.opening = []
        self.actions = np.empty((e.limit, 6), dtype=np.float32)
        self.result = self.bars = None

    @property
    def stop(self):
        return self.result["stop"] if self.result else None

    @property
    def integrated(self):
        return self.stop if self.result else self.body.t * CONTROL

    @property
    def poses(self):
        return self.body.trace[: self.integrated + 1]

    def act(self):
        if self.result:
            raise ValueError("This lane has finished")
        e = self.body
        if self.clock == 20:
            self.obs[17] = 1 - e.t / 2500
        if e.t < 2:
            self.opening.append(self.obs.copy())
        action = self.policy(self.obs)
        if action.shape != (6,) or not np.isfinite(action).all() or (abs(action) > 1).any():
            raise ValueError("Expected six finite clipped motor commands")
        self.actions[e.t] = action
        first = e.t * CONTROL + 1
        e.advance(action)
        # A fall between decisions ends display at the examiner's first invalid
        # sample. Never expose the last substeps of a command after that sample.
        stop = e.stop or e.t * CONTROL
        for sample in range(first, stop + 1):
            _, z, pitch = e.trace[sample, :3]
            if not (0.8 < z < 2 and -1 < pitch < 1):
                e.stop = sample
                break
        if e.stop:
            self.result, self.bars = adjudicate(e)
            return
        if e.next < len(e.bars) and e.x > e.bars[e.next][0]:
            # A new cue can appear only when the last capsule clears the bar.
            e.geometry()
            d, ids = e.view, e.ids
            tail = d.geom_xpos[ids, 0] - abs(d.geom_xmat[ids, 2]) * e.halves - e.radii
            if tail.min() > e.bars[e.next][0] + 0.055:
                e.next += 1
        self.obs = e.obs()

    def advance(self, tick):
        if not 0 <= tick <= END:
            raise ValueError("Time outside the exam")
        while not self.result and self.integrated < tick:
            self.act()

    def record(self):
        if not self.result:
            raise ValueError("Finish before recording a score")
        return dict(
            clock=self.clock,
            calls=self.body.t,
            **self.result,
            commands=sha256(self.actions[: self.body.t].tobytes()).hexdigest(),
            trace=sha256(self.poses.tobytes()).hexdigest(),
            hurdles=[
                {k: b[k] for k in ("hit", "cross", "land", "passed", "check", "jump")}
                for b in self.bars
            ],
        )


class Heat:
    """Advance all lanes to the first decision covering each 20 ms display tick."""

    def __init__(self, lanes):
        self.lanes = tuple(lanes)
        if not 1 <= len(self.lanes) <= 3:
            raise ValueError("One to three lanes are required")
        first = self.lanes[0]
        if any(
            l.integrated
            or l.body.key != first.body.key
            or not np.array_equal(l.initial, first.initial)
            for l in self.lanes
        ):
            raise ValueError("All lanes must start at the same reset")
        self.tick = 0
        self.done = False

    @property
    def ms(self):
        return self.tick * 2

    def next_frame(self):
        if self.done:
            return
        target = min(END, self.tick + PER_FRAME)
        for lane in self.lanes:
            lane.advance(target)
        # A command can finish a little ahead of this screen tick. Keep it
        # invisible until the display catches up to the recorded finish.
        self.done = all(l.result and l.stop <= target for l in self.lanes)
        self.tick = max(l.stop for l in self.lanes) if self.done else target

    def finish(self):
        while not self.done:
            self.next_frame()

    def record(self):
        if not self.done:
            raise ValueError("The field is still racing")
        return dict(
            lanes=[l.record() for l in self.lanes],
            winners=leaders([l.result for l in self.lanes]),
            end=self.tick,
        )
