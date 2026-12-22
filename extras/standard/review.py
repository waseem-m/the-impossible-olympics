"""Public review. No private checkpoints, simulation engine or training process required."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory

from . import analysis as a, courses as c, summaries as s
from .files import HERE, data, digest, read, sha


def envelope(src):
    r = read(src / "manifest.json")
    assert r["protocol"] == c.verify()
    assert set(r["files"]) == {f.name for f in src.iterdir() if f.is_file()} - {"manifest.json"}
    for name, stored in r["files"].items():
        assert sha(src / name) == stored, name
    for name, stored in r["implementation"].items():
        assert sha(HERE / name) == stored, name
    assert r["rules"] == digest(read(src / "seal.json"))
    for k, v in read(src / "selection.json").items():
        assert r["namespace"] == v["namespace"], k
    return r


def audit_resets(src):
    for label, name in (
        ("development", "development"),
        ("validation", "physics-validation"),
        ("confirm", "physics-confirm"),
        ("final", "physics-final"),
    ):
        items = data(src / (name + ".csv"))
        assert [(r["panel"], int(r["key"])) for r in items] == c.trials(label)
        for field in ("mechanics", "collisions", "initial", "qv", "model"):
            assert all(len(r[field]) == 64 for r in items)
            if field in ("mechanics", "collisions"):
                assert len({r[field] for r in items}) == 1
            else:
                key = lambda r: int(r["key"]) if field != "model" else c.bars(r["panel"], int(r["key"]))
                seen = {}
                for r in items:
                    assert r[field] == seen.setdefault(key(r), r[field])
                assert len(set(seen.values())) == len(seen)
    assert len(data(src / "probes.csv")) == 17


def episodes(src, phase, actors):
    mapping = {k[:20]: k for k in actors}
    assert len(mapping) == len(actors)
    with gzip.open(src / (phase + ".csv.gz"), "rt", newline="") as f:
        for row in csv.DictReader(f):
            row["actor"] = mapping[row["actor"]]
            passed = int(row["success"])
            assert passed == (row["status"] == "pass") == bool(row["finish"])
            assert int(row["strict"]) <= passed
            assert not passed or (
                int(row["prefix"]) == 3 and int(row["fall"]) < 0 and int(row["hit"]) < 0
            )
            stop = int(row["stop"])
            assert 0 < stop <= int(row["solver_stop"]) <= 6000
            assert stop + int(row["early_ticks"]) == int(row["solver_stop"])
            if phase != "validation":
                assert int(row["native"]) or int(row["key"]) != c.BASE["final"]
            yield row


def validate(src, inventory, roles, curves):
    actors = {r["actor"] for r in inventory if int(r["searchable"])}
    recorded = defaultdict(dict)
    for row in episodes(src, "validation", actors):
        key = (row["panel"], int(row["key"]))
        who = recorded[row["actor"]]
        assert int(row["draw"]) == -1 and key not in who
        who[key] = int(row["success"])
    assert set(recorded) == actors
    totals = {}
    targets = set(c.trials("validation"))
    for uid, h in recorded.items():
        assert set(h) == targets
        totals[uid] = tuple(
            sum(v for (panel, k), v in h.items() if panel == name) for name in c.PANELS[:2]
        )
    s.verify_selection(inventory, roles, curves, totals)
    return totals


def physical_studies(src):
    hist = read(src / "recount.json")
    stages = data(src / "ancestry.csv")
    assert len(stages) == 6 and stages[0]["origin"] == "0" and stages[-1]["cumulative"] == "15990784"
    for x, y in zip(stages, stages[1:]):
        assert x["sha"] == y["parent"] and x["cumulative"] == y["origin"]
    assert hist["academy_mean"] == [64, 64, 8710] and hist["specialist_mean"] == [413, 64, 31046]
    walkers = data(src / "walkers.csv")
    assert (
        len(walkers) == 170
        and Counter(r["root"] for r in walkers if int(r["eligible"]))
        == read(src / "roots.json")["eligible"]
    )
    tracks = defaultdict(list)
    for r in data(src / "career_phases.csv"):
        tracks[r["history"]].append(r)
    assert set(tracks) == {"historical", *map(str, range(6201, 6207))}
    for career, rows in tracks.items():
        if career == "historical":
            assert len(rows) == 1 and rows[0]["last"] == stages[-1]["sha"]
            continue
        assert len(rows) == 6
        for i, r in enumerate(rows):
            assert r["parent"] == (rows[i - 1]["last"] if i else "")
            assert r["steps"] == stages[i]["inherited_run"] and r["total"] == stages[i]["cumulative"]
            assert int(r["seed"]) == int(career) * 10 + i
    for r in data(src / "duration.csv"):
        assert int(r["decisions"]) in (12582912, 25165824)
        assert int(r["optimizer"]) * 32768 == int(r["decisions"]) * 896
    cont = data(src / "continuations.csv")
    assert len({(r["group"], r["mode"], r["seed"]) for r in cont}) == len(cont)
    seen = {}
    for r in cont:
        assert int(r["steps"]) == 32768 and int(r["updates"]) == 384
        if r["mode"] == "historical":
            assert r["adam"] == "86016"
        else:
            assert r["adam"] == "0"
            key = r["group"], r["seed"]
            stamp = tuple(r[k] for k in ("start", "teacher", "before", "rng", "first"))
            assert seen.setdefault(key, stamp) == stamp
    screens = [data(src / ("screen-" + k + ".csv")) for k in ("academy", "specialist")]
    s.screening(*screens)
    count = sum(int(r["use"]) for cases in screens for r in cases)
    assert len(cont) == 33 + count * 16
    return screens[1]


def recompute(src, out):
    envelope(src)
    audit_resets(src)
    specialists = physical_studies(src)
    inventory = data(src / "inventory.csv.gz")
    roles = data(src / "participants.csv.gz")
    curves = data(src / "curves.csv")
    validation = validate(src, inventory, roles, curves)
    actors = {r["actor"] for r in roles}
    noisy = {
        r["actor"]
        for r in roles
        if int(r["std"])
        and (
            (r["group"] == "spring" and r["role"] in ("early", "last"))
            or (r["group"] in ("rematch", "controls") and r["role"] == "last")
        )
    }
    obs = a.cube(episodes(src, "final", actors))
    stoch = a.cube(episodes(src, "noise", noisy), True)
    assert set(obs) == actors and set(stoch) == noisy
    for r in roles:
        if r["group"] == "dual" and r["method"] in (
            "route-recover",
            "paths-conditional",
            "questions-conditional",
        ):
            rollback = next(
                v
                for v in roles
                if v["group"] == "dual" and v["method"] == "rollback" and r["seed"] == v["seed"]
            )
            assert r["actor"] == rollback["actor"]
    print(
        len(actors),
        "mean deployments",
        len(actors) * 288,
        "races",
        len(noisy) * 144,
        "stochastic races",
        flush=True,
    )
    a.main(roles, obs, stoch, out, specialists)
    s.learning(inventory, curves, validation, out)
    s.against_field(roles, obs, out)
    fields = data(out / "comparisons.csv")
    assert sum(bool(r["holm"]) for r in fields) == len(a.PAIRS)
    assert all(float(r["holm"]) >= float(r["raw_p"]) for r in fields if r["holm"])


def check(source, out):
    if out:
        recompute(source, out)
        return
    with TemporaryDirectory() as d:
        target = Path(d)
        recompute(source, target)
        expected = source.parent / "tables"
        actual = {f.name: sha(f) for f in target.iterdir()}
        assert actual == {f.name: sha(f) for f in expected.iterdir() if f.suffix == ".csv"}
        print("Recomputed", len(actual), "tables from the public records.")


if __name__ == "__main__":
    assert __debug__
    parser = ArgumentParser()
    parser.add_argument("--source", type=Path, default=HERE / "evidence/records")
    parser.add_argument("--write", type=Path)
    opt = parser.parse_args()
    check(opt.source, opt.write)
