"""A matched-start audience experiment. Remove the audience cues, keep the schedule."""
from dataclasses import dataclass
import numpy as np

from arena_runtime.race import Race
from arena_runtime.timeline import Timeline


@dataclass(frozen=True)
class Pair:
    crowd: Timeline
    scheduled: Timeline
    cues: tuple
    prefix_samples: tuple

    @property
    def end(self):
        return max(self.crowd.race.ms, self.scheduled.race.ms)

    @property
    def decisions(self):
        return sum(a.calls for a in self.scheduled.race.lanes)

    def positions(self, i, ms):
        return tuple(run.race.lanes[i].position(min(ms,run.race.ms))[0]
                     for run in (self.crowd,self.scheduled))

    def summary(self):
        result = []
        for tape in (self.crowd,self.scheduled):
            doc = tape.race.receipt()
            result.append({"winners":doc["winners"],"end":doc["end"],
                           "lanes":[{k:a[k] for k in ("name","mm","legal","fall","stop_ms","trace")}
                                    for a in doc["lanes"]]})
        return dict(first_boundary=self.cues[0],prefix_samples=list(self.prefix_samples),
                    observed=result[0],schedule_only=result[1])


def remove_crowd(film):
    """Re-run *every* lane with no manual override or force.

    The control still receives every automatic change, including warnings.
    Check all poses up to and including the first intervened state. A cue
    effective at time zero still has to match the initial qpos and qvel.
    """
    r = film.race
    if not r.done or not r.committed:
        raise ValueError("Finish a race with at least one applied audience cue")
    cues = tuple(sorted({row["effective"] for row in r.committed}))
    alone = Timeline(Race(r.ticket,r.registry))
    while not alone.race.done:
        alone.advance()
    samples = []
    for a,b in zip(r.lanes,alone.race.lanes,strict=True):
        if a.initial != b.initial or a.entry.fingerprint != b.entry.fingerprint:
            raise ValueError("Initial conditions or controller differ")
        n = min(cues[0]//a.dt+1,len(a.q))
        if n != min(cues[0]//b.dt+1,len(b.q)) or not np.array_equal(a.q[:n],b.q[:n]):
            raise ValueError("Trajectory changed before the first cue")
        samples.append(n)
    alone.race.receipt()
    return Pair(film,alone,cues,tuple(samples))
