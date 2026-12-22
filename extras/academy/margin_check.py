"""Recreate the between-sample sensitivity check from public mean policies.

Save the sampled gaps and fractional witnesses separately. No change to a grade.
"""

import argparse
from collections import Counter
import csv
from io import StringIO
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from academy.environment import HOME
from academy.exam import RADII, centres, trial
from academy.examine import ARMS, SEEDS
from academy.projection import Students
from academy.tables import SAFETY, SKILLS
from geometry import distance
from tools.between import sweep


def witness(q, axes, bar):
    x, height = bar["x"], bar["height"]
    d = distance(axes, RADII, x, height)
    w = sweep("walk", q, x, height, d)
    tick = w["closest_tick"]
    i = int(tick)
    mix = tick - i
    right = min(i + 1, len(q) - 1)
    # Independent planar formula for the fractional pose. sweep() used the
    # native MuJoCo transforms. No new dynamics or contact forces are inferred.
    v = (1.0 - mix) * q[i] + mix * q[right]
    gaps = distance(centres(v[None]), RADII, x, height)[0]
    axis = int(gaps.argmin())
    assert abs(gaps[axis] * 1000 - w["sampled_mm"]) < 1e-7
    return dict(
        bar=bar["bar"],
        height_m=height,
        min_discrete_mm=float(d.min() * 1000),
        ruling=w["interpolation"],
        witness_tick=tick,
        capsule=axis,
        witness_mm=w["sampled_mm"],
        left_mm=float(d[i, axis] * 1000),
        right_mm=float(d[right, axis] * 1000),
        extra_poses=w["extra_poses"],
    )


def inspect_seed(job):
    seed, rows = job
    output = []
    with Students(seed=seed) as students:
        for row in rows:
            arm, key = ARMS[row["arm"]], int(row["key"])
            path, _ = students.source(arm, 128)
            result, bars, env = trial(path, "race", key)
            assert result["success"] and result["stop"] == row["stop"] and len(bars) == 3
            q = env.trace[: result["stop"] + 1]
            axes = centres(q)
            details = [witness(q, axes, b) for b in bars]
            state = max(SAFETY.index(b["ruling"]) for b in details)
            mm = min(b["witness_mm"] for b in details)
            assert state == row["sweep"] and np.float32(round(mm, 5)) == row["mm"]
            output.extend(dict(seed=seed, arm=arm, key=key, **b) for b in details)
    return output


def reproduce(workers):
    with np.load(HOME / "evidence/confirm.npz", allow_pickle=False) as z:
        data = z["exam"]
        assert list(z["skills"]) == list(SKILLS)
    selected = (
        (data["skill"] == SKILLS.index("race")) & (data["unit"] == 128) & (data["success"] == 1)
    )
    assert np.array_equal(selected, data["sweep"] > 0)
    legal = data[selected]
    assert len(np.unique(legal[["arm", "seed", "key"]])) == len(legal)
    jobs = [(s, legal[legal["seed"] == s]) for s in SEEDS]
    with get_context("fork").Pool(workers) as pool:
        recs = [row for group in pool.imap(inspect_seed, jobs) for row in group]
    assert len(recs) == 3 * len(legal)
    print(f"{len(legal)} legal finishes,", Counter(r["ruling"] for r in recs))
    buf = StringIO()
    w = csv.DictWriter(buf, fieldnames=list(recs[0]), lineterminator="\n")
    w.writeheader()
    for r in recs:
        w.writerow({k: f"{v:.7f}" if k.endswith("_mm") else v for k, v in r.items()})
    return buf.getvalue().encode("ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Choose a positive worker count")
    evidence = reproduce(args.workers)
    if args.verify:
        assert evidence == (HOME / "evidence/umpire/interpolation.csv").read_bytes()
    else:
        with args.out.open("xb") as f:
            f.write(evidence)
