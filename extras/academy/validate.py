"""Check the compact study without raw training folders or any evaluation bank."""

import argparse
from collections import Counter, defaultdict
from itertools import product
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory
import shutil

import numpy as np
from scipy.stats import t as student

from academy import check_pilots, exploration, rates, signals, transfer
from academy.analysis import Review, FAMILY
from academy.environment import HOME, LESSONS
from academy.examine import menu, PASSKEYS, SEEDS
from academy.export import verify
from academy.projection import read_csv
from academy.replay import NAMES
from academy.timetable import ARMS, plan
from academy.train import SLOT, sha

DATA = HOME / "evidence"
PER_FIT = SLOT * 384


def randomization(deltas):
    """Two-sided sign randomization on paired differences, counting integer sums including zeros."""
    paths = Counter({0: 1})
    for delta in deltas:
        layer = Counter()
        for total, n in paths.items():
            layer[total + delta] += n
            layer[total - delta] += n
        paths = layer
    assert sum(paths.values()) == 2 ** len(deltas)
    limit = abs(sum(deltas))
    return sum(k for d, k in paths.items() if abs(d) >= limit) / 2 ** len(deltas)


def inference(counts, n):
    changes = [k / n for k in counts]
    centre = mean(changes)
    size = len(counts)
    error = stdev(changes) / sqrt(size)
    multiplier = student.isf(0.05 / (2 * 4), size - 1)
    return dict(
        estimate=centre,
        lower=centre - error * multiplier,
        upper=centre + error * multiplier,
        sign_p=randomization(counts),
        positive=sum(v > 0 for v in counts),
        negative=sum(v < 0 for v in counts),
    )


def confirm_numbers(actual, expected, tol=1.0e-7):
    for key, value in expected.items():
        if isinstance(value, str):
            assert value == actual[key], (key, actual[key], value)
        else:
            assert isclose(float(actual[key]), value, rel_tol=0, abs_tol=tol), (
                key,
                actual[key],
                value,
            )


def primary(data, root):
    """Independent row reduction. No use of Review.scores, duet, sign_p or crossed."""
    expected = {
        (s, a, u, t): list(keys) for s in SEEDS for a in ARMS for (u, t), keys in menu(a, s).items()
    }
    assert len(data) == sum(map(len, expected.values()))
    assert set(np.unique(data["success"])).issubset({0, 1})
    for k, block in root.blocks.items():
        assert block["key"].tolist() == expected.pop(k)
    assert not expected
    final = {}
    for j, name in enumerate(ARMS):
        for seed in SEEDS:
            block = root.blocks[seed, name, 128, "race"]
            assert len(block) == len(PASSKEYS)
            assert all(int(v["arm"]) == j and int(v["seed"]) == seed for v in block)
            valid = (
                (block["fall"] < 0)
                & (block["hit"] < 0)
                & (block["prefix"] == 3)
                & (block["metres"] >= 24)
                & (block["stop"] <= 6000)
            )
            # The stored distance is rounded to five decimals.
            certain = abs(block["metres"] - 24) > 0.00001
            assert np.array_equal(valid[certain], block["success"][certain])
            assert np.all(block["success"] == (block["sweep"] > 0))
            final[name, seed] = int(sum(map(int, block["success"])))
    return final


def effects(final, rows):
    assert tuple(r["arm"] for r in rows) == FAMILY
    exact = []
    for r in rows:
        counts = [final[r["arm"], s] - final["direct", s] for s in SEEDS]
        metrics = inference(counts, len(PASSKEYS))
        confirm_numbers(r, metrics)
        exact.append((metrics["sign_p"], r))
    floor = 0.0
    for i, (prob, row) in enumerate(sorted(exact, key=lambda x: x[0])):
        floor = max(floor, min(1.0, prob * (len(exact) - i)))
        confirm_numbers(row, {"holm": floor})


def match_record(left, right):
    """Count finishes a start at a time, independently of the vectorized analysis."""
    wins = losses = ties = no_winner = 0
    gaps = []
    for a, b in zip(left, right, strict=True):
        assert a["key"] == b["key"]
        if a["success"] and b["success"]:
            gap = int(a["stop"]) - int(b["stop"])
            gaps.append(gap)
            wins += int(gap < 0)
            losses += int(gap > 0)
            ties += int(gap == 0)
        elif a["success"]:
            wins += 1
        elif b["success"]:
            losses += 1
        else:
            no_winner += 1
    return dict(
        win=wins,
        loss=losses,
        tie=ties,
        both_out=no_winner,
        both_valid=len(gaps),
        net=(wins - losses) / len(left),
        time_delta_s=mean(gaps) / 500 if gaps else "",
    )


def pairings(root, rows):
    remaining = {(s, a, b) for s, a, b in product(SEEDS, ARMS, ARMS) if a != b}
    for r in rows:
        s, a, b = int(r["seed"]), r["arm"], r["opponent"]
        remaining.remove((s, a, b))
        expected = match_record(root.blocks[s, a, 128, "race"], root.blocks[s, b, 128, "race"])
        confirm_numbers(r, expected)
    assert not remaining


def check_ledger(path, seeds):
    rows = read_csv(path)
    lookup = {(r["arm"], int(r["seed"])): r for r in rows}
    assert len(rows) == len(lookup) and set(lookup) == set(product(ARMS, seeds))
    originals = {}
    for (name, s), r in lookup.items():
        order = Counter(plan(name, s))
        for lesson in LESSONS:
            assert int(r[lesson]) == order[lesson] * SLOT * 3
        assert sum(int(r[k]) for k in LESSONS) == int(r["decisions"]) == PER_FIT
        assert originals.setdefault(s, r["initial"]) == r["initial"]
        assert int(r["falls"]) + int(r["cuts"]) <= int(r["attempts"])
        assert all(0 <= float(r[k]) <= 1 for k in ("saturation", "clip"))
    assert len(set(originals.values())) == len(seeds)
    return lookup


def check_public(main):
    proofs = {}
    for folder, seeds in (("athletes", SEEDS[:1]), ("graduates", SEEDS[1:])):
        verify(HOME / folder)
        card = json.loads((HOME / folder / "manifest.json").read_text())
        assert card["group"] == "confirm"
        for r in card["entries"]:
            a, s, u = r["arm"], r["seed"], r["unit"]
            assert s in seeds and r["slot"] == 3 * u and r["decisions"] == u * SLOT * 3
            assert r["name"] == f"{NAMES[a]} {s} u{u:03}"
            assert r["section"] == f"{a}-{s}-u{u:03}"
            proofs[a, s, u] = r["source_sha256"]
    for k, r in main.items():
        assert proofs[*k, 128] == r["final"]
        assert proofs[*k, 64]
    assert len(proofs) == 7 * 9 + 15 * 7 * 2
    return proofs


def table_check(dest, rows):
    actual = read_csv(dest)
    for x, y in zip(actual, rows, strict=True):
        assert set(x) == set(y)
        confirm_numbers(x, y)


def commands(folder, proofs):
    meta = json.loads((folder / "audit.json").read_text())
    assert (
        meta["source"] == sha(HOME / "signals.py")
        and meta["slots"] == 384
        and meta["group"] == "confirm"
    )
    for filename, d in meta["hashes"].items():
        assert d == sha(folder / filename)
    checks = read_csv(folder / "receipts.csv")
    remaining = set(product(ARMS, SEEDS, signals.DAYS))
    for r in checks:
        slot = r["arm"], int(r["seed"]), int(r["unit"])
        remaining.remove(slot)
        if slot in proofs:
            assert r["checkpoint"] == proofs[slot]
    assert not remaining
    starts = read_csv(folder / "starts.csv")
    assert len(starts) == meta["comparisons"] == len(SEEDS) * len(ARMS) * 4 * 24
    for r in starts:
        for k in ("unit", "seed", "key"):
            r[k] = int(r[k])
        for k in signals.FIELDS:
            r[k] = float(r[k])
        assert int(r["red"]) == int(r["why"] == "pass")
        assert int(r["green"]) <= 1 - int(r["green_fall"])
        assert r["left"] == int(r["why"] == "Left zone")
        if abs(float(r["green_x"]) - 6) > 0.00001:
            assert r["green"] == int(not r["green_fall"] and float(r["green_x"]) >= 6)
        assert abs(r["movement"] - (float(r["green_x"]) - float(r["red_x"]))) < 0.000011
        assert 0 <= r["change"] <= 2.0
    table, summary = signals.summary(starts, SEEDS, signals.DAYS, ARMS, signals.KEYS)
    table_check(folder / "students.csv", table)
    table_check(folder / "effects.csv", summary)
    return len(starts)


def probes(folder, main, proofs):
    rows = read_csv(folder / "actors.csv")
    assert len(rows) == len(SEEDS) * sum(map(len, transfer.COACHES.values()))
    groups = defaultdict(list)
    for r in rows:
        s, t, a = int(r["seed"]), r["task"], r["coach"]
        assert t in transfer.COACHES and a in transfer.COACHES[t] and s in SEEDS
        assert (
            r["source"] == sha(HOME / "transfer.py")
            and r["tiny"] == "False"
            and r["group"] == "confirm"
        )
        u = 0 if a == "fresh" else 64 if t == "race" else 128
        donor = main["direct", s]["initial"] if not u else proofs[a, s, u]
        assert r["transfer"] == donor and int(r["before"]) == u * 3 * SLOT
        assert int(r["after"]) == SLOT * transfer.SECTIONS[t][-1]
        groups[s, t].append(r)
    for (_s, t), g in groups.items():
        assert sorted(r["coach"] for r in g) == sorted(transfer.COACHES[t])
        for tag in ("stream", "other", "after"):
            assert len({v[tag] for v in g}) == 1
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        shutil.copyfile(folder / "results.csv", path / "results.csv")
        transfer.analyze(path)
        assert sha(folder / "contrasts.csv") == sha(path / "contrasts.csv")
    return sum(int(r["after"]) for r in rows)


def sensitivity(folder, root, main):
    proof = json.loads((folder / "proof.json").read_text())
    assert proof["source"] == sha(HOME / "rates.py") and proof["primary"] == sha(
        folder.parent / "confirm.npz"
    )
    seeds = tuple(proof["seeds"])
    assert seeds == SEEDS[:4] and proof["count"] == len(seeds) * len(ARMS) * len(PASSKEYS)
    path = folder.parent / "sensitivity-ledger.csv"
    assert sha(path) == proof["actors"]
    other = check_ledger(path, seeds)
    for k, r in other.items():
        assert r["initial"] == main[k]["initial"]
    for filename, d in proof["tables"].items():
        assert sha(folder / filename) == d
    initial = {(a, s): rates.series(root.blocks[s, a, 128, "race"]) for a, s in other}
    later = rates.unpack(read_csv(folder / "starts.csv"), seeds, PASSKEYS)
    table_check(folder / "paired.csv", rates.paired(initial, later, seeds))
    return len(other) * PER_FIT


def agreement(record):
    """Even a compensating pair of errors must fail the independent geometry check."""
    for label in ("jumps", "passes"):
        assert int(record["native_" + label]) == int(record[label])
    for category in ("terminal", "pass", "jump", "hit", "timing"):
        assert int(record[category + "_differences"]) == 0
    assert len(record["trace"]) == 64 and len(bytes.fromhex(record["trace"])) == 32


def native(folder, root, main):
    audits = read_csv(folder / "graduation.csv")
    assert len(audits) == len(main) == len(set((r["arm"], r["seed"]) for r in audits))
    for record in audits:
        agreement(record)
        a, s = record["arm"], int(record["seed"])
        assert record["checkpoint"] == main[a, s]["final"]
        b = root.blocks[s, a, 128, "race"]
        assert int(record["poses"]) == int(b["stop"].sum()) + len(b)
        assert int(record["passes"]) == b["success"].sum()
        assert int(record["jumps"]) == b["jumps"].sum()
        assert int(record["starts"]) == len(b) and int(record["bars"]) == 3 * len(b)
    issues = json.loads((folder / "flags.json").read_text())
    print(
        "Additional MuJoCo check",
        sum(int(r["poses"]) for r in audits),
        "poses,",
        len(issues),
        "flags",
    )
    assert not issues


def check(data):
    check_pilots.main()
    root = Review(data / "confirm.npz")
    assert root.slots == 384 and root.seeds == list(SEEDS)
    results = primary(root.data, root)
    effects(results, read_csv(data / "summary/primary.csv"))
    pairings(root, read_csv(data / "summary/head_to_head.csv"))
    with TemporaryDirectory() as tmp:
        dest = Path(tmp)
        root.write(dest)
        for p in dest.glob("*.csv"):
            assert sha(p) == sha(data / "summary" / p.name), p.name
    main = check_ledger(data / "confirm-ledger.csv", SEEDS)
    exploration.read(data / "exploration.csv", main)
    sources = check_public(main)
    native(data / "umpire", root, main)
    n = commands(data / "signals", sources)
    transfer_fits = probes(data / "transfer", main, sources)
    extra = sensitivity(data / "rate-test", root, main)
    print(len(root.data), "exam records,", n, "command pairs")
    print(
        "PPO decisions",
        len(main) * PER_FIT,
        "primary,",
        extra,
        "alternate,",
        transfer_fits,
        "transfer",
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run the checker without optimization")
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--data", type=Path, default=DATA)
    check(args.parse_args().data)
