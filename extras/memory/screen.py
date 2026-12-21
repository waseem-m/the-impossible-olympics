"""Apply the dated retention and running screen. No final-study inputs."""
from argparse import ArgumentParser
from pathlib import Path
import csv
import json

from memory.train import PILOT, PILOT_SEEDS


def select(cells, unit=20):
    d = {(r["arm"], int(r["seed"]), r["skill"]): int(r["passes"])
         for r in cells if int(r["unit"]) == unit}
    skills = ("stand", "recover", "run")
    assert set(d) == {(a, s, t) for a in PILOT for s in PILOT_SEEDS for t in skills}
    assert all(0 <= n <= 24 for n in d.values())
    def both(a):
        return all(d[a, s, "run"] > 0 for s in PILOT_SEEDS)
    scores = {a: {t: sum(d[a, s, t] for s in PILOT_SEEDS) for t in skills} for a in PILOT}
    options = [a for a in PILOT if a != "plain" and scores[a]["run"] >= scores["plain"]["run"] - 6
               and (both(a) or not both("plain"))]

    def rank(a):
        r = scores[a]
        return min(r["stand"], r["run"]), r["stand"] + r["run"], r["recover"], -PILOT[a]
    choice = max(options, key=rank) if options and max(x["run"] for x in scores.values()) >= 12 else None
    return dict(scores=scores, eligible=options, choice=choice, weight=PILOT.get(choice))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("table", type=Path)
    p.add_argument("--unit", type=int, default=20, choices=(20, 28))
    a = p.parse_args()
    with a.table.open() as f:
        print(json.dumps(select(list(csv.DictReader(f)), a.unit), indent=2))
