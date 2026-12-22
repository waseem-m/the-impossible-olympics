"""Recompute the development-only observation pilot and advancement rule from frozen records."""

import argparse
import csv
import gzip
import hashlib
import itertools
import json
from math import isclose
from pathlib import Path
from statistics import mean


def load(p):
    with (gzip.open if p.suffix == ".gz" else open)(p, "rt", newline="") as f:
        return list(csv.DictReader(f))


def check(folder):
    rows = load(folder / "all.csv.gz")
    cells = load(folder / "aggregate.csv")
    decision = json.loads((folder / "gate.json").read_bytes())
    if (folder / "recovery.json").exists():
        rec = json.loads((folder / "recovery.json").read_bytes())
        assert rec["new_trials"] == 240 and not rec["extra_training"]
        assert len(rec["preserved"]) == 7 and list(rec["graded"]) == ["5201-direct-full"]
        assert rec["implementation"] == hashlib.sha256(Path(__file__).with_name("pilot_replay.py").read_bytes()).hexdigest()
        for key, path in (("attempts", "all.csv.gz"), ("aggregate", "aggregate.csv"), ("gate", "gate.json")):
            assert rec[key] == hashlib.sha256((folder / path).read_bytes()).hexdigest()
    assert len(rows) == 8 * 5 * 48 and len(cells) == 40
    trials = set(itertools.product(("standard", "shifted"), range(9510000, 9510024)))
    seed_block, pair, endpoints = {}, {}, {}
    cost = []
    schedules = ("direct", "sequential")
    modes = ("original", "full")
    for s, arm, mode in itertools.product((5201, 5202), schedules, modes):
        d = folder / f"{s}-{arm}-{mode}"
        doc = json.loads((d / "receipt.json").read_bytes())
        assert (doc["seed"], doc["schedule"], doc["mode"]) == (s, arm, mode)
        assert doc["decisions"] == 1048576 and doc["optimizer"] == 28672
        assert sorted(map(int, doc["marks"])) == [0, 8, 16, 24, 32]
        assert hashlib.sha256((d / "progress.csv").read_bytes()).hexdigest() == doc["progress"]
        assert seed_block.setdefault(s, doc["initial"]) == doc["initial"]
        covariates = [doc[k] for k in ("order", "settings", "first", "code", "design")]
        assert pair.setdefault((s, arm), covariates) == covariates
        expected = (["stand"] + ["recover"]*2 + ["run"]*4 + ["up"]*2 +
                    ["stride"]*4 + ["low"]*3 + ["race"]*16) if arm == "sequential" else ["race"]*32
        assert doc["order"] == expected
        cost.append(float(doc["cpu"]))
        log = load(d / "progress.csv")
        assert [r["skill"] for r in log] == expected
        assert [int(r["slot"]) for r in log] == list(range(1, 33))
        for key in ("extra_actor", "extra_critic"):
            assert all(float(r[key]) == 0 for r in log if r["skill"] in ("stand", "recover", "run", "up"))
            assert (float(log[-1][key]) > 0) == (mode == "full")
            if mode == "original":
                assert not any(float(r[key]) for r in log)
        for slot in (0, 8, 16, 24, 32):
            def current(r):
                return (int(r["seed"]), r["schedule"], r["mode"], int(r["slot"])) == (s, arm, mode, slot)

            cases = list(filter(current, rows))
            cell, = filter(current, cells)
            assert len(cases) == 48 and {(r["panel"], int(r["key"])) for r in cases} == trials
            assert all(int(r["draw"]) == -1 and 0 <= int(r["prefix"]) <= 3 for r in cases)
            for r in cases:
                assert int(r["success"]) == (r["status"] == "pass") == bool(r["finish"])
                assert not int(r["success"]) or (int(r["prefix"]) == 3 and int(r["hit"]) < 0)
            seconds = [int(r["stop"])*.002 for r in cases if int(r["success"])]
            assert len(seconds) == int(cell["success"])
            assert isclose(float(cell["rate"]), len(seconds)/48, abs_tol=1e-10)
            if seconds:
                assert isclose(float(cell["speed_mps"]), mean(24/t for t in seconds))
            else:
                assert cell["speed_mps"] == ""
            for key in ("prefix", "metres"):
                assert isclose(float(cell[key]), mean(float(r[key]) for r in cases), abs_tol=1e-10)
            if slot == 32:
                endpoints[s, arm, mode] = (len(seconds), float(cell["prefix"]))
    assert len(set(seed_block.values())) == 2
    for arm in schedules:
        deltas = []
        for s in seed_block:
            a, b = [endpoints[s, arm, k] for k in modes]
            deltas.append(((b[0] - a[0])/48, b[1] - a[1]))
            print(arm, s, "neutral", a, "extra", b)
        for values, expected in zip(deltas, decision[arm]["full_minus_masked"], strict=True):
            assert all(isclose(x, y, abs_tol=1e-12) for x, y in zip(values, expected, strict=True))
        gains, progress = zip(*deltas)
        passed = min(gains) >= -.1 and (min(gains) >= .1 or min(progress) >= .5)
        assert passed == decision[arm]["consider_expansion"]
        print(arm, "consider expansion", passed)
    print("Verified 8 fits, 1,920 development races, trained CPU hours", round(sum(cost)/3600, 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=Path(__file__).parent / "evidence/pilot")
    check(parser.parse_args().folder)
