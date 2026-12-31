"""Original, receipt-bound timing study runs under its own imports on a private pipe."""

import json
import sys

from rival import duel

from .body import Skeleton


class Challenge:
    def __init__(self, runner, seed, key):
        self.match = duel.Match(duel.Card(runner, seed, key))
        self.skeleton = [Skeleton(l.body.model, "biped", l.poses[0, 0]) for l in self.match.lanes]
        self.result = None

    def step(self, ms, call=False):
        m = self.match
        if call and not m.announce():
            raise ValueError("Your call is already committed")
        m.advance(min(duel.END, ms // 2))
        if m.done and self.result is None:
            self.result = m.record()
        return self.frame(m.tick, m.can_act)

    def review(self):
        if self.result is None:
            raise ValueError("Wait for the finish")
        # Both timelines are now public. Use actual saved poses through the last
        # physics sample, even if a fall ended the game between frame times.
        tick = self.match.tick
        return {"history": [self.frame(k, False) for k in [*range(0, tick, duel.INTERVAL), tick]]}

    def frame(self, tick, hidden):
        m = self.match
        # Suppress every opponent-dependent value including camera bounds until commitment.
        rows = []
        for lane, s in zip(m.lanes, self.skeleton):
            i = min(tick, lane.last)
            q = lane.poses[i]
            j = max(0, i - 50)
            v = float((q[0] - lane.poses[j, 0]) / max(0.002, (i - j) * 0.002))
            when = lane.when * 2 if lane.j is not None and lane.when <= i else None
            rows.append(
                dict(
                    x=float(q[0] - lane.poses[0, 0]),
                    v=v,
                    pose=s.pose(q),
                    radii=s.radius,
                    ms=i * 2,
                    law=3 if when is not None and 2000 <= i * 2 - when < 9000 else 0,
                    call=when,
                    result=dict(metres=lane.body.x, failure="fall" if lane.body.fallen else None)
                    if lane.out is not None and i >= lane.out
                    else None,
                )
            )
            if hidden:
                break
        return dict(
            ms=tick * 2,
            lanes=rows,
            open=hidden,
            done=m.done and tick == m.tick,
            target=None if m.pressed is None else int(duel.TIMES[m.target]) * 2,
            winner=self.result and self.result["winner"],
        )


if __name__ == "__main__":
    duel.archive.inspect()
    print('{"ready":true}', flush=True)
    game = None
    for line in sys.stdin:
        try:
            op = json.loads(line)
            if "runner" in op:
                game = Challenge(**op)
                out = game.step(0)
            elif "review" in op:
                out = game.review()
            elif "verify" in op:
                duel.repeat(game.result)
                out = {"verified": True}
            else:
                out = game.step(**op)
            print(json.dumps(out, allow_nan=False, default=lambda n: n.item()), flush=True)
        except Exception as exc:
            print(json.dumps(dict(error=str(exc) or type(exc).__name__)), flush=True)
