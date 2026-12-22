"""Post-rehearsal clock sensitivity. See CLOCK.md for the fixed comparison."""

from argparse import ArgumentParser
import csv
from itertools import product
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from actors import actor
from academy.analysis import estimate, save
from academy.bell import Heat, Lane
from academy.environment import HOME, layout
from academy.exam import trial
from academy.examine import ARMS, SEEDS
from academy.projection import Students
from academy.train import sha

KEYS = range(334002, 334026)


def experiment(path, key):
    policy = actor(path)
    ordinary, changed = Lane(policy, key), Lane(policy, key, 20)
    run = Heat([ordinary, changed])
    run.finish()
    np.testing.assert_array_equal(ordinary.opening[0], changed.opening[0])
    np.testing.assert_array_equal(ordinary.poses[:5], changed.poses[:5])
    a, b = ordinary.opening[1], changed.opening[1]
    assert np.flatnonzero(a != b).tolist() == [17]
    assert a[17] == np.float32(1 - 1 / 1500) and b[17] == np.float32(1 - 1 / 2500)
    n = min(ordinary.body.t, changed.body.t)
    u, v = ordinary.actions[:n], changed.actions[:n]
    changes = np.nonzero(np.any(u != v, axis=1))[0]
    first = int(changes[0]) if len(changes) else -1
    assert first != 0 and np.array_equal(u[0], v[0])
    reference, bars, body = trial(path, "race", key)
    assert reference == ordinary.result and bars == ordinary.bars
    np.testing.assert_array_equal(body.trace[: reference["stop"] + 1], ordinary.poses)
    # Preserve small non-zero changes. The standard summary writer rounds floats.
    result = dict(key=key, first_change=first, second_delta=repr(float(np.abs(u[1] - v[1]).mean())))
    for prefix, lane in (("normal", ordinary), ("slow", changed)):
        record = lane.record()
        for field in ("success", "prefix", "status", "stop", "fall", "hit", "metres", "trace"):
            result[prefix + "_" + field] = record[field]
    return result


def examine(seed):
    rows = []
    with Students(seed=seed) as catalog:
        for arm in ARMS:
            path, proof = catalog.source(arm, 128)
            for k in KEYS:
                rows.append(
                    dict(seed=seed, arm=arm, mean=proof["mean_sha256"], **experiment(path, k))
                )
    return rows


def summarize(rows):
    ids = [(int(r["seed"]), r["arm"], int(r["key"])) for r in rows]
    assert ids == list(product(SEEDS, ARMS, KEYS))
    assert len({layout("race", k) for k in KEYS}) == 6

    def matrix(column):
        return np.asarray([float(r[column]) for r in rows]).reshape(len(SEEDS), len(ARMS), len(KEYS))

    def values(prefix):
        ok = matrix(prefix + "_success")
        p = matrix(prefix + "_prefix")
        hit, fall = (matrix(prefix + "_" + k) >= 0 for k in ("hit", "fall"))
        assert np.isin(ok, [0, 1]).all() and np.isin(p, range(4)).all()
        assert (ok <= (p == 3)).all() and not ((ok > 0) & (hit | fall)).any()
        return dict(legal=ok, prefix=p, hit=hit * 1.0, fall=fall * 1.0)

    a, b = values("normal"), values("slow")
    first = matrix("first_change")
    assert np.isin(first, [-1, *range(1, 1500)]).all()
    delta = matrix("second_delta")
    assert ((delta > 0) == (first == 1)).all()
    for key in ("normal", "slow"):
        assert all(
            r[key + "_status"] in ("pass", "invalid", "timeout", "contact", "fall") for r in rows
        )
    effects = []
    splits = []
    for index, arm in [(slice(None), "all"), *enumerate(ARMS)]:

        def reduce(x, column=index):
            return x[:, column].reshape(len(SEEDS), -1)

        x, y = (reduce(t["legal"]) for t in (a, b))
        for s, seed in enumerate(SEEDS):
            row = dict(
                seed=seed,
                arm=arm,
                n=x.shape[1],
                both=int((x[s] * y[s]).sum()),
                normal_only=int((x[s] * (1 - y[s])).sum()),
                slow_only=int(((1 - x[s]) * y[s]).sum()),
                neither=int(((1 - x[s]) * (1 - y[s])).sum()),
                prefix_changed=int(reduce(a["prefix"] != b["prefix"])[s].sum()),
                changed_at_second=int(reduce(first == 1)[s].sum()),
                changed_later=int(reduce(first > 1)[s].sum()),
                mean_second_delta=float(reduce(delta)[s].mean()),
            )
            assert row["both"] + row["normal_only"] + row["slow_only"] + row["neither"] == row["n"]
            for name in a:
                row[name + "_delta"] = reduce(b[name] - a[name])[s].mean()
            splits.append(row)
        for metric in a:
            av, bv = (reduce(t[metric]).mean(axis=1) for t in (a, b))
            effects.append(
                dict(arm=arm, metric=metric, normal=av.mean(), slow=bv.mean(), **estimate(bv - av))
            )
    return splits, effects


def read(folder):
    proof = json.loads((folder / "audit.json").read_bytes())
    for k, v in proof["hashes"].items():
        assert sha(folder / k) == v
    assert proof["sources"] == sources()
    with (folder / "starts.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == proof["pairs"] == 2688
    actors = {}
    for library in ("athletes", "graduates"):
        for e in json.loads((HOME / library / "manifest.json").read_bytes())["entries"]:
            if e["unit"] == 128:
                actors[e["arm"], e["seed"]] = e["mean_sha256"]
    assert len(actors) == 112
    for r in rows:
        assert r["mean"] == actors[r["arm"], int(r["seed"])]
    with TemporaryDirectory() as folder2:
        for name, table in zip(("blocks", "effects"), summarize(rows), strict=True):
            dest = Path(folder2) / (name + ".csv")
            save(dest, table)
            assert dest.read_bytes() == (folder / dest.name).read_bytes()
    print(len(rows), "paired inputs and 16 seed blocks validated")


def sources():
    return {
        p: sha(HOME / p)
        for p in (
            "bell.py",
            "clock_check.py",
            "environment.py",
            "exam.py",
            "CLOCK.md",
            "athletes/manifest.json",
            "graduates/manifest.json",
        )
    }


def main(folder, workers):
    if workers <= 0:
        raise ValueError("Use at least one worker")
    folder.mkdir(parents=True, exist_ok=False)
    initial = sources()
    total = 0
    with (
        get_context("fork").Pool(min(workers, len(SEEDS))) as pool,
        (folder / "starts.csv").open("x") as stream,
    ):
        for result in pool.imap(examine, SEEDS):
            if not total:
                writer = csv.DictWriter(stream, fieldnames=list(result[0]), lineterminator="\n")
                writer.writeheader()
            writer.writerows(result)
            stream.flush()
            total += len(result)
            print(total, "paired clock tests", flush=True)
    assert initial == sources()
    with (folder / "starts.csv").open() as f:
        parts, table = summarize(list(csv.DictReader(f)))
    save(folder / "blocks.csv", parts)
    save(folder / "effects.csv", table)
    proof = dict(
        pairs=total,
        sources=initial,
        hashes={p.name: sha(p) for p in sorted(folder.glob("*.csv"))},
    )
    with (folder / "audit.json").open("x") as f:
        json.dump(proof, f, indent=2)
        f.write("\n")
    read(folder)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.verify:
        read(a.folder)
    else:
        main(a.folder, a.workers)
