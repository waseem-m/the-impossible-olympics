"""Recount the locked studies independently from their published episode records."""

import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
from pathlib import Path

import numpy as np
from scipy.stats import t

SHORT = ("plain", "coach", "recent", "review", "late")
FIELD = SHORT + ("direct", "progressive")
A = tuple(range(3301, 3317))
M = tuple(range(4101, 4117))


def rows(f):
    with (gzip.open if f.suffix == ".gz" else open)(f, "rt", newline="") as file:
        yield from csv.DictReader(file)


def original(folder):
    ledger = list(rows(folder / "confirm-ledger.csv"))
    assert len(ledger) == len({(r["seed"], r["arm"]) for r in ledger}) == 112
    for seed in A:
        block = [r for r in ledger if int(r["seed"]) == seed]
        assert len(block) == 7 and len({r["initial"] for r in block}) == 1
        assert all(int(r["decisions"]) == 12582912 for r in block)
    src = folder / "confirm.npz"
    with np.load(src, allow_pickle=False) as d:
        names, labels = list(d["arms"]), list(d["skills"])
        assert list(d["seeds"]) == list(A)
        x = d["exam"]
    # The public archive encodes the task and arm as integer column indices.
    final = x[(x["skill"] == labels.index("race")) & (x["unit"] == 128)]
    rates = {}
    for v in rows(folder / "summary/final.csv"):
        a = v["arm"]
        z = final[final["arm"] == names.index(a)]
        assert len(z) == len(set(zip(z["seed"], z["key"]))) == 1536
        assert int(v["legal"]) == z["success"].sum()
        rates[a] = np.array([z[z["seed"] == i]["success"].mean() for i in A])
    assert len(rates) == 7
    compare(folder / "summary/primary.csv", rates, 0.9875, 4)
    stand = x[(x["arm"] == names.index("academy")) & (x["skill"] == labels.index("stand"))]
    early, late = [
        np.array(
            [stand[(stand["seed"] == i) & (stand["unit"] == u)]["success"].sum() for i in A], dtype=int
        )
        for u in (4, 128)
    ]
    reference = [
        r
        for r in rows(folder / "summary/retention.csv")
        if r["arm"] == "academy" and r["skill"] == "stand"
    ]
    severe = (early >= 18) & (late <= 6) & (early - late >= 12)
    assert len(reference) == 16
    for r in reference:
        i = A.index(int(r["seed"]))
        assert early[i] == round(24 * float(r["then"])) and late[i] == round(24 * float(r["now"]))
        assert severe[i] == bool(int(r["severe"]))
    print(
        "Academy",
        {k: int(round(1536 * v.mean())) for k, v in rates.items()},
        "severe",
        severe.sum(),
        hashlib.sha256(src.read_bytes()).hexdigest(),
    )


def compare(path, samples, level, n):
    published = list(rows(path))
    assert len(published) == n
    for r in published:
        delta = samples[r["arm"]] - samples[r["reference"]]
        assert len(delta) == 16
        width = t.ppf((1 + level) / 2, 15) * delta.std(ddof=1) / 4
        m = delta.mean()
        np.testing.assert_allclose(
            [m, m - width, m + width],
            [float(r[k]) for k in ("estimate", "lower", "upper")],
            atol=6e-9,
            rtol=0,
        )
        assert (
            int(r["positive"]) == (delta > 1e-12).sum() and int(r["negative"]) == (delta < -1e-12).sum()
        )


def memory(folder):
    tally = defaultdict(dict)
    for name in ("study", "races"):
        for r in rows(folder / name / "exams.csv.gz"):
            method, seed, key, stage, task = (
                r["arm"],
                int(r["seed"]),
                int(r["key"]),
                int(r["unit"]),
                r["skill"],
            )
            if (task == "stand" and stage in (3, 4, 128)) or (task == "race" and stage == 128):
                b = tally[method, task, stage, seed]
                assert key not in b
                b[key] = int(r["success"])
    results = {}
    for task, n in (("stand", 24), ("race", 96)):
        for name in FIELD:
            values = []
            for seed in M:
                b = tally[name, task, 128, seed]
                assert set(b) == set(range(411000, 411000 + n))
                values.append(sum(b.values()))
            results[name, task] = np.array(values)
    compare(folder / "study/summary/primary.csv", {k: results[k, "stand"] / 24 for k in SHORT}, 0.9875, 4)
    compare(folder / "races/summary/contrasts.csv", {k: results[k, "race"] / 96 for k in FIELD}, 0.975, 2)
    for name in FIELD:
        severe = None
        if name in SHORT:
            stage = 3 if name in ("review", "late") else 4
            parts = [tally[name, "stand", stage, seed] for seed in M]
            assert all(set(b) == set(range(411000, 411024)) for b in parts)
            early = np.array([sum(b.values()) for b in parts])
            late = results[name, "stand"]
            severe = int(((early >= 18) & (late <= 6) & (early - late >= 12)).sum())
        print(
            name,
            "balance",
            results[name, "stand"].sum(),
            "race",
            results[name, "race"].sum(),
            "severe",
            severe,
        )


if __name__ == "__main__":
    assert __debug__
    p = argparse.ArgumentParser()
    p.add_argument("--academy", type=Path, default=Path("academy/evidence"))
    p.add_argument("--memory", type=Path)
    args = p.parse_args()
    original(args.academy)
    if args.memory:
        memory(args.memory)
