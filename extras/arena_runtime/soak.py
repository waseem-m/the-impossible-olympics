"""Exercise every clock and event with repeatable crowd cues. No fit or archived starts."""

import argparse
from collections import Counter
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random

from arena_runtime.desk import SUGGESTED
from arena_runtime.race import Race, rerun
from arena_runtime.registry import Registry
from arena_runtime.settings import PRESETS, DURATIONS, Ticket, Physics, DEFAULT


def challenges():
    rng = random.Random(482301)
    dry = (Physics(15, 5, 5), Physics(160, 200, 100))
    wet = (
        Physics(density=40, viscosity=20, current=-150),
        Physics(density=180, viscosity=300, current=150),
    )
    for j, secs in enumerate(DURATIONS):
        for i, name in enumerate(PRESETS):
            pool = name == "pool"
            levels = wet if pool else dry
            first, second = levels if (i + j) % 2 == 0 else levels[::-1]
            names = SUGGESTED[name]
            if not pool:
                # Keep one cat in the field to run the entire clock even if both bipeds fall.
                names = (names[0], names[1], "Spring" if i % 2 else "Jolt")
            opts = {}
            if name == "hurdles" or name == "ice" and j % 2 == 1:
                opts = dict(
                    heights=tuple(rng.choice([5, 12, 26, 41, 55]) for _ in range(7)),
                    first_cm=rng.choice([500, 1400]),
                    gap_cm=rng.choice([600, 1400]),
                    barriers=name != "hurdles",
                )
            if name == "pool" or j == 2:
                opts["plan"] = ((200, first), (1000, DEFAULT), (9600, second), (13400, DEFAULT))
            start = first if j in (1, 3) else DEFAULT
            t = Ticket(
                event=name,
                names=names,
                seconds=secs,
                physics=start,
                key=rng.randrange(42000000, 49000000),
                **opts,
            )
            yield t, first, second


def test_case(ticket, first, second, book):
    sim = Race(ticket, book)
    for when, override, push in (
        (620, second, 0),
        (660, None, 0),
        (4320, first, 0),
        (6820, None, 0),
        (11020, second if ticket.pool else None, 0 if ticket.pool else -150),
        (11220, None, 0),
        (ticket.end - 200, second, 0),
    ):
        sim.advance(when)
        assert sim.ms == when
        stamp = sim.intervene(override, push)
        assert when <= stamp < when + sim.quantum
    doc = sim.finish()
    assert doc["end"] == ticket.end and doc["applied"] == 7
    for row, lane in zip(doc["lanes"], sim.lanes, strict=True):
        assert row["calls"] * lane.period == row["substeps"] * lane.dt == row["stop_ms"]
        assert row["fall"] or lane.ms == ticket.end
        assert len(row["bars"]) == len(ticket.course())
    checked = rerun(doc, book)
    assert checked.receipt() == doc
    h = hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()
    return dict(
        ticket=asdict(ticket),
        receipt=h,
        cues=doc["applied"],
        steps=sum(r["substeps"] for r in doc["lanes"]),
        actions=sum(r["calls"] for r in doc["lanes"]),
        falls=sum(r["fall"] for r in doc["lanes"]),
    )


def run(folder):
    book = Registry()
    folder.mkdir(exist_ok=False, parents=True)
    counts = Counter()
    for t, a, b in challenges():
        print(t.event, t.seconds, t.key, flush=True)
        case = test_case(t, a, b, book)
        with (folder / f"{t.event}-{t.seconds}.json").open("x") as f:
            json.dump(case, f, indent=2)
            f.write("\n")
        counts.update({k: case[k] for k in ("cues", "steps", "actions", "falls")})
        counts["matches"] += 1
    print(dict(counts), flush=True)
    summarize(folder)


def summarize(folder):
    rows = []
    for ticket, _, _ in challenges():
        case = json.loads((folder / f"{ticket.event}-{ticket.seconds}.json").read_text())
        actual = Ticket(**case.pop("ticket"))
        if actual != ticket:
            raise ValueError("The ticket generator and saved cases disagree")
        rows.append(dict(event=ticket.event, seconds=ticket.seconds, key=ticket.key, **case))
    with (folder / "summary.csv").open("x") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    run(p.parse_args().output)
