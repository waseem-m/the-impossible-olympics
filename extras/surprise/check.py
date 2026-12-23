"""Check curriculum, pairing, exposure, blind input parity and reproducible scores."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean
from collections import defaultdict

from surprise import course as c, learner as l, pilot as p

SUMMARY = ("metres", "finish", "reaches", "survives", "steady", "pre", "initial", "interval", "recovery")
BASE = c.RECORD / "pilot"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def copy_units(root, destination, entries):
    for spec in entries:
        phase, a, s, rounds = spec[:4]
        d = root / f"{phase}-{s}-{a}"
        data = json.loads((d / "complete.json").read_bytes())
        want = {"complete.json", "runs.csv"}
        if data["fit"]:
            want.update(("training.csv", "behaviour.csv"))
            for step, note in ((rounds // 2, "halfway"), (rounds, "final")):
                weights = p.MODELS / d.name / f"{s}-{a}/{step}.pt"
                assert c.sha(weights) == data["fit"][note]
        assert {i.name for i in d.iterdir()} == want
        out = destination / d.name
        out.mkdir(parents=True, exist_ok=False)
        for name in want:
            with (out / name).open("xb") as f:
                f.write((d / name).read_bytes())
            assert c.sha(out / name) == c.sha(d / name)


def probe():
    path = c.RECORD / "probe"
    evidence = json.loads((path / "receipt.json").read_bytes())
    assert evidence["protocol"] == c.sha(c.HERE / "PROBE.md")
    assert evidence["raw"] == c.sha(path / "runs.csv")
    for name, digest in c.provenance()["files"].items():
        assert evidence["files"][name] == digest
    rows = read(path / "runs.csv")
    assert sum(int(r["stop"]) for r in rows) == evidence["decisions"]
    for r in rows:
        for field in ("key", "finish", "stop"):
            r[field] = int(r[field])
        r["metres"] = float(r["metres"])
    c.check_baselines(rows)


def audit(root, entries):
    by_seed = defaultdict(list)
    by_reset, data, costs = {}, {}, []
    for spec in entries:
        phase, arm, seed, rounds, keys, events = spec
        d = root / f"{phase}-{seed}-{arm}"
        proof = json.loads((d / "complete.json").read_bytes())
        assert proof["spec"] == json.loads(json.dumps(spec))
        for k, v in p.version().items():
            if k not in ("mujoco", "torch", "numpy"):
                assert v == proof["version"][k], k
        train, ex = proof["fit"], proof["eval"]
        for file, digest in ex["sums"].items():
            assert c.sha(d/file) == digest
        rows = read(d / "runs.csv")
        assert [(int(r["key"]), r["event"]) for r in rows] == [(k, e) for k in keys for e in events]
        assert sum(int(r["stop"]) for r in rows) == ex["decisions"]
        for r in rows:
            assert r["arm"] == arm and int(r["seed"]) == seed
            assert len(r["whole"]) == len(r["start"]) == 64
            assert 0 < int(r["stop"]) <= c.LIMIT and (r["finish"] == "0" or int(r["stop"]) == c.LIMIT)
            key, event = int(r["key"]), r["event"]
            assert by_reset.setdefault(key, r["start"]) == r["start"]
            assert r["schedule"] == " ".join(f"{i}-{w}" for i, w in c.plan(event, key))
            assert all(math.isfinite(float(r[f])) for f in SUMMARY)
            assert r["reaches"] >= r["survives"] >= r["restored"] >= r["steady"] >= r["finish"]
            if not int(r["restored"]):
                assert abs(float(r["recovery"])) < 1e-9
            assert (seed, arm, key, event) not in data
            data[seed, arm, key, event] = r
        cost = dict(seed=seed, arm=arm, eval_ticks=ex["decisions"], eval_cpu=ex["worker_cpu"])
        if seed:
            assert train["arm"] == arm and train["seed"] == seed
            assert train["decisions"] == rounds * l.SIZE
            assert train["updates"] == rounds * l.EPOCHS * l.SIZE // l.BATCH
            assert train["train"] == c.sha(d / "training.csv")
            assert all(train[k] == proof["version"][k] for k in p.version())
            by_seed[seed].append((train["first"], train["init"], train["parameters"]))
            stats = read(d / "training.csv")
            assert [int(r["step"]) for r in stats] == list(range(l.SIZE, l.SIZE * rounds + 1, l.SIZE))
            for r in stats:
                assert int(r["seed"]) == seed and r["arm"] == arm
                assert sum(int(r[w]) for w in c.rn.WORLDS) == l.SIZE
                assert all(math.isfinite(float(x)) for k, x in r.items() if k != "arm")
            sense = read(d / "behaviour.csv")
            assert len(sense) == len(rows)*4
            for idx, r in enumerate(rows):
                span = sense[4*idx:4*idx+4]
                expected = [0, 0, 0, 0]
                plan = c.plan(r["event"], int(r["key"]))
                stop = int(r["stop"])
                for (a, w), (b, _) in zip(plan, plan[1:]+((stop, 0),)):
                    expected[w] += max(0, min(stop, b) - a)
                assert expected == [int(t["ticks"]) for t in span]
                assert [t["law"] for t in span] == list(c.rn.WORLDS)
                assert all(all(t[k] == r[k] for k in ("arm", "seed", "key", "event")) for t in span)
            cost.update({k: train[k] for k in ("decisions", "updates", "worker_cpu", "update_cpu")})
            cost.update({w: sum(int(r[w]) for r in stats) for w in c.rn.WORLDS})
        else:
            assert train is None
        costs.append(cost)
    for seed, group in by_seed.items():
        assert len(set(group)) == 1 and len(group) == sum(s[2] == seed for s in entries)
    for key in by_reset:
        assert data[0, "dark", key, "earth"]["whole"] == data[0, "present", key, "earth"]["whole"]
    return data, costs


def totals(data, entries):
    out = []
    for phase, arm, seed, _, keys, events in entries:
        for event in ("changes", *events):
            races = [data[seed, arm, k, e] for k in keys for e in events if
                     (e != "earth" if event == "changes" else e == event)]
            n = len(races)
            row = dict(arm=arm, seed=seed, event=event, n=n)
            for f in SUMMARY:
                row[f] = mean(float(r[f]) for r in races)
            out.append(row)
    return out


def gate(rows):
    d = {(r["arm"], r["seed"], r["event"]): r["metres"] for r in rows}
    decision = []
    for m in ("coach", "copy", "label"):
        dif = [d[m, s, "changes"] - d["ppo", s, "changes"] for s in p.PILOT]
        dark = mean(d[m, s, "changes"] for s in p.PILOT) - d["dark", 0, "changes"]
        earth = mean(d[m, s, "earth"] for s in p.PILOT) - d["dark", 0, "earth"]
        decision.append(dict(arm=m, per_seed=dif, vs_ppo=mean(dif), vs_dark=dark, earth=earth,
                        qualifies=m != "label" and min(dif) > 0 and mean(dif) >= 2 and
                        dark >= 4 and earth >= -5))
    return decision


def export(root):
    entries = p.jobs()
    data, cost = audit(root, entries)
    rows = totals(data, entries)
    if root != BASE:
        copy_units(root, BASE, entries)
        c.write_csv(BASE / "summary.csv", rows)
        c.write_csv(BASE / "cost.csv", cost)
        c.note(BASE / "decision.json", gate(rows))
    else:
        assert json.loads((BASE / "decision.json").read_bytes()) == gate(rows)
        for file, table in (("summary", rows), ("cost", cost)):
            got = read(BASE / f"{file}.csv")
            assert len(got) == len(table)
            for a, b in zip(got, table):
                assert set(a) == set(table[0])
                assert a == {k: str(b.get(k, "")) for k in a}
    for r in rows:
        if r["event"] == "changes":
            print(r["arm"], r["seed"], round(r["metres"], 2), round(r["finish"]*r["n"]), r["n"])
    for row in gate(rows):
        print(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true")
    opts = parser.parse_args()
    probe()
    export(c.OUT / "pilot" if opts.export else BASE)
