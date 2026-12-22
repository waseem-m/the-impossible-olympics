"""Extra tests for the registered race extension. Never write to the original study."""
from argparse import ArgumentParser
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import numpy as np
from academy.analysis import save
from academy.environment import EXAMS
from academy.exam import trial
from academy.train import SLOT, sha
from memory import baselines, grade, restart, study, train
from memory.baselines import ADDED, AGES
from memory.study import PROBE, EXAM, TOUR, RESTART, SEEDS

FIELD = (*study.ARMS, *ADDED)
OUTPUT = Path(__file__).parent / "evidence" / "races"


def order(a, s):
    if a in ADDED:
        return baselines.schedule(a, s)
    return train.curriculum(a, s)[0]


def homework(a, seed):
    """New exams only. Old grades are joined by seed, age, athlete, task and start."""
    if a in ADDED:
        tests = {(3*u, "race"): PROBE for u in AGES}
        tests.update({(384, t): PROBE for t in EXAMS})
        tests[384, "race"] = EXAM
        tests[384, "tour"] = TOUR
        if a == "direct":
            tests[192, "race"] = EXAM
        return tests
    old = study.menu(a, seed)
    return {(3*u, "race"): PROBE for u in AGES if (3*u, "race") not in old}


def directory(root, a):
    return root / ("field" if a in ADDED else "study")


def validate(root, s):
    regular = grade.check(root / "study", study.arms(30.), s, train.SLOTS)
    extra = {a: baselines.receipt(root / "field", a, s) for a in ADDED}
    reports = dict(**regular, **extra)
    ref = regular["plain"]
    for a, r in reports.items():
        assert r["marks"]["0"] == ref["marks"]["0"]
        assert sum(r["decision_counts"].values()) == 128 * 3 * SLOT
        assert r["decision_counts"]["race"] == (128 if a == "direct" else 64)*3*SLOT
        assert all(r[k] == ref[k] for k in ("reads", "draws", "optimizer_steps"))
        assert {str(3*u) for u in AGES} <= r["marks"].keys()
    return reports


def validate_follow(root, s):
    before, _ = restart.audit(root / "study", root / "restarts", s)
    expected = before[0]
    records, jobs = [], []
    for a in ADDED:
        folder = root / f"extra-transfer/{a}-{s}"
        record = json.loads((folder / "complete.json").read_text())
        path, slot, count = restart.origin(root / "field", s, a)
        assert record["source"] == sha(path) and record["code"] == sha(Path(restart.__file__))
        assert (record["arm"], record["seed"]) == (a, s)
        assert record["prep"] == slot*SLOT and record["previous_race"] == count*SLOT
        for k in ("other", "rng", "settings", "extra"):
            assert record[k] == expected[k]
        for st in restart.STAGES:
            actor = folder / f"{st}.pt"
            assert record["marks"][str(st)] == sha(actor)
            jobs.extend((actor, s, a, st, k) for k in RESTART)
        row, _, lane = trial(path, "race", RESTART[0])
        q = lane.trace[:row["stop"]+1].copy()
        check, _, e = trial(folder / "0.pt", "race", RESTART[0])
        assert check == row
        np.testing.assert_array_equal(q, e.trace[:row["stop"]+1])
        records.append(record)
    return records, jobs


def tasks(root, s):
    for a in FIELD:
        folder = directory(root, a) / f"{a}-{s}"
        for (slot, t), keys in sorted(homework(a, s).items()):
            for k in keys:
                yield folder, a, s, slot, t, k


def execute(root, operation, seeds, workers):
    assert len(set(seeds)) == len(seeds) and set(seeds) <= set(SEEDS)
    start = monotonic()
    with get_context("fork").Pool(workers) as pool:
        if operation == "transfer":
            pairs = [(s, a) for s in seeds for a in ADDED]
            dest = root / "extra-transfer"
            assert not any((dest / f"{a}-{s}").exists() for s, a in pairs)
            jobs = [(root / "field", dest, s, a, restart.STAGES) for s, a in pairs]
            for r in pool.imap_unordered(restart.fit, jobs):
                print("restarted", *r, flush=True)
            return
        dest = root / ("extra-grades" if operation == "grade" else "extra-transfer")
        dest.mkdir(parents=True, exist_ok=True)
        for s in seeds:
            validate(root, s)
            if operation == "grade":
                rows = list(pool.imap(grade.examine_one, tasks(root, s), chunksize=6))
            else:
                _, jobs = validate_follow(root, s)
                rows = list(pool.imap(restart.examine, jobs, chunksize=6))
            save(dest / f"{s}.csv", rows)
            print(operation, s, len(rows), round(monotonic()-start, 2), flush=True)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("operation", choices=["grade", "transfer", "score-transfer"])
    p.add_argument("root", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    execute(args.root, args.operation, args.seeds, args.workers)
