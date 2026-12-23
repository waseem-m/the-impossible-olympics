"""Collect fully sealed score cohorts from local receipts. Never calls an environment."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from tier1 import rivals as rv, sprint
from tier1.common import CORE, EVENTS, FORK, HERE, HZ, SEEDS, read, sha, root, safe_write
from tier1.examine import resolve
from tier1.obstacles import BARS, PANEL, INTERVAL
from tier1.refinement import PRACTICE, PUPILS, RECOVERY
from tier1.train import AUDIT, checkpoint, motor_dir


def same(table, key, value):
    assert table.setdefault(key, value) == value, key


def compact(blob, output):
    data = json.dumps(blob, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if output.exists():
        assert gzip.decompress(output.read_bytes()) == data
        return

    def dump(f):
        # Omit the host OS, filename and filesystem timestamp from compressed records.
        with gzip.GzipFile(fileobj=f, filename="", mode="wb", mtime=0,
                           compresslevel=6) as z:
            z.write(data)

    safe_write(output, dump)
    assert gzip.decompress(output.read_bytes()) == data


def course(body, study):
    living = study == "living"
    if living:
        base, keys, methods, fixed = rv.living(body), rv.group(body), PRACTICE, ["parent"]
    else:
        assert study == "sd1" and body == "cat"
        base, keys, methods, fixed = root()/"sd1", PUPILS, RECOVERY, ["early", "late"]
    seal = base/"sealed.json"
    lock = read(seal)
    assert lock["rules"] == sha(HERE/"HURDLES.md")
    pairs = [(0, m) for m in fixed]+[(s, a) for s in keys for a in methods]
    records, runs, checks, opp = [], {}, {}, {}
    for s, a in pairs:
        f = base/"final"/f"{s}-{a}.json"
        r = read(f)
        assert (r["seed"], r["arm"], r["body"]) == (s, a, body)
        cfg, path, d = resolve(body, a, s)
        assert d == base and sha(path) == r["actor"] and sha(seal) == r["sealed"]
        if s:
            m = read(path.parent/"done.json")
            assert r["actor"] == lock["actors"][f"{s}-{a}"] == m["actor"]
            assert m["decisions"] == (98304 if living else 32768)
            assert m["seed"] == s+10000*living
            runs[f"{s}-{a}"] = m
        expected = [(k, p) for k in range(6410000, 6410096) for p in PANEL]
        if s and living:
            expected += [(k, "attacked") for k in range(6450000, 6450096)]
        assert [(q["key"], q["panel"]) for q in r["rows"]] == expected
        assert r["commands"] == sum(q["commands"] for q in r["rows"])
        for u in r["rows"]:
            same(checks, u["key"], u["start"])
            assert 0 <= u["prefix"] <= BARS[body]
            assert bool(u["legal"]) == (u["time"] is not None)
            if u["legal"]:
                assert u["time"] == u["stop"]*INTERVAL[body] and not (u["fall"] or u["hit"])
                assert u["prefix"] == BARS[body]
            assert (0 <= u["choice"] < 6) == (u["panel"] == "attacked")
        records.append(dict(**r, digest=sha(f)))
    if living:
        x = read(base/"challenge.json")
        bank = rv.obstacle_table(body, "test")
        assert x["seal"] == sha(seal) and x["test"] == sha(base/"bank/test.json")
        fixed_id = int(rv.obstacle_table(body, "practice")["scores"].mean(0).argmin())
        for s in keys:
            folder = rv.opponent(body, s, "layout")
            assert sha(folder/"policy.pt") == lock["actors"][f"{s}-rival"]
            met = read(folder/"done.json")
            z = x["actions"][str(s)]
            assert z["fixed"] == met["fixed"] == fixed_id
            assert z["learned"] == rv.actions(bank, rv.Selector(folder)).tolist()
            assert z["hand"] == np.where(bank["sensors"][:, 8] < met["median"], 5, 0).tolist()
        opp = dict(x, scores=bank["scores"].tolist(), active=bank["active"].tolist(),
                   keys=bank["keys"].tolist())
    return dict(study=study, body=body, blocks=keys, methods=methods, lock=lock, fixed=fixed,
                records=records, runs=runs, opponent=opp)


def check_motors(body, seed, age):
    out, shared = {}, {}
    for a in (*CORE, *(FORK if age else [])):
        child = a in FORK
        fp = checkpoint(body, a, seed)
        if (body, a) == ("cat", "T1"):
            m = AUDIT[f"{seed}_Blitz"]
            same(shared, "fresh", (m["init"], m["poses"]))
            out[a] = dict(reused=True, init=m["init"], poses=m["poses"], actor=sha(fp),
                          samples=4915200)
            continue
        d = motor_dir(body, a, seed)
        m = read(d/"done.json")
        assert m["origin"] == sha(d/"origin.json")
        stats = m["totals"]
        n = m["samples"]
        assert n == (2400 if body == "cat" else 3000)*(400 if child else sprint.ROUNDS[body])
        assert sum(stats["used"]) == n
        if child:
            same(shared, "fork", (m["init"], stats["poses"], m["optimizer_steps"]))
            assert stats["used"] == [n*i//120 for i in (78, 14, 14, 14)]
        else:
            same(shared, "fresh", (m["init"], stats["poses"]))
            if a != "T1":
                same(shared, "matched", (stats["first"], stats["used"], m["optimizer_steps"]))
                assert stats["used"] == [n//2]+[n//6]*3
            else:
                assert stats["used"] == [n, 0, 0, 0]
        assert stats["switches"] == (0 if a in ("T1", "T5") else 2*stats["slots"])
        out[a] = dict(**m, actor=sha(fp))
    return out


def track(body):
    hz = HZ[body]
    blocks, runs, eligible, records, checks, opponents, choices = SEEDS[body], {}, [], [], {}, {}, {}
    for s in blocks:
        d = sprint.directory(body, s)
        choice = read(d/"choice/selection.json")
        assert choice["rules"] == sha(HERE/"PROTOCOL.md")
        age = choice["chosen"]
        choices[s] = choice
        runs[s] = check_motors(body, s, age)
        exams = [(a, "final", EVENTS) for a in CORE]
        if age is not None:
            eligible.append(s)
            fp = sprint.parent(body, s)
            lock = read(d/"sealed.json")
            challenge = read(d/"challenge.json")
            assert lock["parent"] == sha(fp) and challenge["sealed"] == sha(d/"sealed.json")
            assert challenge["test"] == sha(d/"bank/test.json")
            t = sprint.table(d/"bank", "test")
            validation = sprint.table(d/"bank", "practice")
            fixed = validation["scores"][..., 0].mean(0).argmin(-1).tolist()
            assert challenge["fixed"] == fixed
            for mode in ("state", "clock"):
                assert sha(d/mode/"policy.pt") == lock[mode]
                assert rv.actions(t, rv.Selector(d/mode)).tolist() == challenge[mode]
            for k, start in zip(t["keys"], t["resets"], strict=True):
                same(checks, int(k), str(start))
            for a in FORK:
                assert runs[s][a]["actor"] == lock[a]
            opponents[s] = dict(challenge, active=t["active"].tolist(),
                                scores=t["scores"].tolist(), keys=t["keys"].tolist(), lock=lock)
            exams.extend((a, "final", EVENTS) for a in ("parent", *FORK))
            exams.extend((a, "attacked", sprint.SINGLE) for a in FORK)
        for a, kind, events in exams:
            source = "T6" if a == "parent" and age == sprint.ROUNDS[body] else a
            f = d/kind/(source+".json")
            z = read(f)
            assert z["athlete"] == (sha(fp) if a == "parent" else runs[s][a]["actor"])
            assert z["engine"] == sha(HERE/"sprint.py")
            assert z["split"] == ("ordinary" if kind == "final" else "test")
            assert [(u["key"], u["event"]) for u in z["rows"]] == [
                (k, e) for k in sprint.block(z["split"]) for e in events]
            for u in z["rows"]:
                k, e = u["key"], u["event"]
                same(checks, k, u["start"])
                if kind == "final":
                    same(checks, (k, e), (u["onset"], u["plan"]))
                    if e in sprint.DYNAMIC:
                        same(checks, ("onset", k), u["onset"])
                assert u["commands"] == sum(u["applied"]) <= sum(u["plan"]) == 20*hz
                assert all(v <= w for v, w in zip(u["applied"], u["plan"], strict=True))
                assert u["metres"]+1.e-9 >= u["credited"]
                assert u["response"] == u["at_a2"]-u["at_a"]
                assert u["recovery"] == u["at_b2"]-u["at_b"]
            records.append(dict(**z, seed=s, arm=a, digest=sha(f), kind=kind))
    return dict(study="running", body=body, blocks=blocks, eligible=eligible,
                runs=runs, records=records, choices=choices, opponent=opponents)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohort", choices=("cat-sd1", "cat-living", "biped-living",
                                      "cat-running", "biped-running"))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    b, kind = args.cohort.split("-")
    data = track(b) if kind == "running" else course(b, kind)
    args.out.mkdir(exist_ok=True, parents=True)
    target = args.out/(args.cohort+".json.gz")
    compact(data, target)
    print(args.cohort, sum(len(u["rows"]) for u in data["records"]), sha(target))
