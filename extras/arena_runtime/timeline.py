"""Projection, instant review and verified resimulation. No file of animation frames."""
from dataclasses import dataclass

from arena_runtime.race import FRAME, Race
from arena_runtime.settings import Ticket, Physics


def lens(previous, positions):
    """Side-on view. The line stays at 17.5% until the leader reaches 25 m.

    All active lanes share the same scale. An eliminated runner stays at the
    fall position and can leave the shot without slowing the leader camera.
    """
    left, span = previous
    back, front = min(positions), max(positions)
    goal = max(40., (front - back + 4.) / .67)
    span = max(goal * .98, span + .12 * (goal - span))
    target = min(back - .17 * span, max(-7., front - span * .80))
    left += .105 * (target - left)
    left = max(front - .89 * span, min(back - .17 * span, left))
    return left, span


@dataclass(frozen=True)
class View:
    left: float
    span: float
    active: Physics
    manual: bool
    force: int


class Timeline:
    """Draw at a previous tick without altering the simulator or the receipt."""
    def __init__(self, race):
        self.race = race
        self.views = []
        self.record()

    def record(self):
        r = self.race
        i = r.ms // FRAME
        prev = (-7., 40.) if not i else (self.views[i-1].left, self.views[i-1].span)
        active = [a for a in r.lanes if not a.done or a.ms >= r.ms]
        if active:
            prev = lens(prev, [a.position(r.ms)[0] for a in active])
        item = View(*prev, r.active, r.manual is not None, r.push)
        self.views[i:i+1] = [item]
        assert len(self.views) == i + 1

    def intervene(self, *args, **kwargs):
        when = self.race.intervene(*args, **kwargs)
        self.record()
        return when

    def advance(self):
        if not self.race.done:
            self.race.next_frame()
            self.record()

    def view(self, ms):
        if not 0 <= ms <= self.race.ms or ms % 10:
            raise ValueError("Inspect a recorded 10 ms instant")
        v = self.views[ms // FRAME]
        if ms % FRAME:
            # Only interpolate the camera. Native MuJoCo poses exist at 10 ms.
            w = self.views[ms // FRAME + 1]
            return View((v.left+w.left)/2, (v.span+w.span)/2, v.active, v.manual, v.force)
        return v

    @classmethod
    def replay(cls, receipt, registry):
        """Reconstruct the full projection history and compare every receipt field."""
        film = cls(Race(Ticket(**receipt["ticket"]), registry))
        r = film.race
        for row in receipt["events"]:
            asked = row["asked"]
            while not r.done and r.ms < asked:
                film.advance()
            if asked != r.ms or r.done:
                raise ValueError("Invalid audience cue")
            override = Physics(**row["override"]) if row["override"] else None
            if row["effective"] != film.intervene(override, row["push"]):
                raise ValueError("Changed audience cue")
        while not r.done:
            film.advance()
        if r.receipt() != receipt:
            raise ValueError("Cannot reproduce this receipt with the loaded policies and simulator")
        return film


def contacts(lane, ms):
    """Hide solver stages from an action that extends past the displayed instant."""
    if lane.pool:
        return set()
    return {i for i, t in lane.e.contacts if (t + 1) * lane.dt <= ms}


def pace(lane, ms):
    # Trailing 0.4 seconds. No use of a sample after the camera timestamp.
    if not ms or (lane.done and ms > lane.ms):
        return 0.
    t0 = max(0, ms - 400)
    return (lane.position(ms)[0] - lane.position(t0)[0]) * 1000 / (ms - t0)


def jump_time(row, dt):
    for kind in ("hit", "cross"):
        for bar in row["bars"]:
            if bar[kind] >= 0:
                return bar[kind] * dt
    return row["stop_ms"]


def close_call(doc):
    """Return a magnification target. Never designate a winner by distance alone."""
    ranked = sorted(((-r["mm"], i) for i, r in enumerate(doc["lanes"]) if r["legal"]))
    if len(ranked) < 2:
        return None
    (a, i), (b, j) = ranked[:2]
    return i, j, (b - a) / 1000.
