"""Prespecified continuation when the short interference pilot cannot run."""
from argparse import ArgumentParser
from pathlib import Path
import csv
import json

from academy.analysis import save
from memory.grade import check, grade
from memory.screen import select
from memory.train import PILOT, PILOT_SEEDS, run


def extension(arm, seed):
    return {(84, skill): range(400200, 400224) for skill in ("stand", "recover", "run")}


def conclude(full, short, workers):
    with (short / "grades/pilot.csv").open() as f:
        assert select(list(csv.DictReader(f)))["choice"] is None
    for seed in PILOT_SEEDS:
        earlier = check(short, PILOT, seed, 60)
        longer = check(full, PILOT, seed, 84)
        for arm, row in earlier.items():
            assert row["marks"].items() <= longer[arm]["marks"].items()
    out = full / "grades"
    grade(full, PILOT, PILOT_SEEDS, 84, extension, out, workers)
    rows = []
    for seed in PILOT_SEEDS:
        with (out / f"{seed}.csv").open() as f:
            trials = list(csv.DictReader(f))
        for a in PILOT:
            for t in ("stand", "recover", "run"):
                xs = [int(r["success"]) for r in trials if r["skill"] == t and r["arm"] == a]
                assert len(xs) == 24
                rows.append(dict(seed=seed, arm=a, unit=28, skill=t, passes=sum(xs), starts=len(xs)))
    save(out / "pilot.csv", rows)
    decision = select(rows, 28)
    (out / "selection.json").write_text(json.dumps(decision, indent=2))
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("full", type=Path)
    p.add_argument("--grade", type=Path, help="Short pilot directory for verification")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if a.grade:
        conclude(a.full, a.grade, a.workers)
    else:
        run(a.full, PILOT, PILOT_SEEDS, 84, a.workers)
