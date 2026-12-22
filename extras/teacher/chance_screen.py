"""Compare all correction policies before learning an adaptive choice."""
from argparse import ArgumentParser
from collections import defaultdict
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, process_time
import json

import numpy as np

from academy.analysis import save
from academy.environment import layout
from academy.train import sha
from teacher import last_bar as b, relay as r, chance

DEST = r.HERE/"evidence/second-chance"
STUDY = r.HERE/"SECOND_CHANCE.md"
CANDIDATES = tuple(range(len(chance.OPTIONS)))


def inputs():
    return {p.name: sha(p) for p in (Path(__file__), Path(chance.__file__), STUDY,
                                    Path(b.__file__), Path(r.__file__), b.DEST/"receipt.json")}


def trial(job):
    skill, key, first, previous = job
    begin = process_time()
    group, obs, actual, audits = chance.branches(skill, key, first, previous)
    return group, obs, actual, audits, process_time()-begin


def measure(rows):
    return dict(n=len(rows), wins=sum(int(t["success"]) for t in rows),
                consecutive=sum(int(t["prefix"]) for t in rows),
                ticks=sum(int(t["stop"]) for t in rows if int(t["success"])),
                contacts=sum(int(t["hit"])>=0 for t in rows),
                falls=sum(int(t["fall"])>=0 for t in rows),
                sensitive=sum(t["sweep"]=="overlap" for t in rows))


def rank(row):
    return -row["wins"], -row["consecutive"], row["ticks"], row["choice"]


def winner(row):
    legal = int(row["success"])
    return -legal, -int(row["prefix"]), legal*int(row["stop"]), int(row["choice"])


def group(rows):
    out = defaultdict(list)
    for row in rows:
        out[row["skill"], int(row["key"])].append(row)
    for (skill, key), items in out.items():
        assert [int(y["choice"]) for y in items] == list(CANDIDATES)
        assert len({int(y["tick"]) for y in items}) == 1
        start = int(items[0]["tick"])
        if start < 0:
            assert len({y["trace"] for y in items}) == 1 and not any(int(y["changed"]) for y in items)
        assert all(0 <= int(y["changed"]) <= chance.WIDTH for y in items)
        assert all(int(y["on"]) < 0 or int(y["on"]) >= start for y in items)
    return out


def score(data, keys):
    matrix = group(data)
    assert list(matrix) == list(product(r.TASKS, keys))
    fixed, bounds = [], []
    filters = {"right": lambda gap,j,d: 0<=j<3, "left": lambda gap,j,d: j>=3,
               "immediate": lambda gap,j,d: gap==1.8, "later": lambda gap,j,d: gap==1.1,
               "all": lambda *args: True}
    for kind in ("race", "tour", "high", "both"):
        blocks = [v for (s,k),v in matrix.items() if kind==s or kind=="both" or
                  (kind=="high" and layout(s,k)[2][1]>=.32)]
        if not blocks:
            continue
        def outcome(choice):
            subset = [choice(block) for block in blocks]
            old = np.array([int(v[0]["success"]) for v in blocks])
            new = np.array([int(v["success"]) for v in subset])
            return dict(**measure(subset), rescued=int(sum(new>old)), damaged=int(sum(new<old)))
        for j, (gap,motor,offset) in enumerate(chance.OPTIONS):
            fixed.append(dict(skill=kind, choice=j, gap=gap, motor=motor, bias=offset,
                              **outcome(lambda v: v[j])))
        for label, allow in filters.items():
            valid = [i for i, args in enumerate(chance.OPTIONS) if i==0 or allow(*args)]
            oracle = outcome(lambda v: min((v[j] for j in valid), key=winner))
            bounds.append(dict(skill=kind, options=label, **oracle))
    base, *rest = [v for v in fixed if v["skill"]=="both"]
    selected = min([base,*rest], key=rank)
    ceiling = bounds[-1]
    decision = "stop" if ceiling["wins"]-base["wins"]<6 else (
        "fixed" if ceiling["wins"]-selected["wins"] <= 3 else "learn")
    return {"fixed": fixed, "ceiling": bounds}, dict(choice=selected["choice"], best=selected["wins"],
            current=base["wins"], perfect=ceiling["wins"], next=decision)


def run(dest, workers, quick):
    start = monotonic()
    b.verify()
    dest.mkdir(parents=True, exist_ok=False)
    keys = b.TRAIN[:1] if quick else b.TRAIN
    jobs = [(s, k, k==keys.start, True) for s,k in product(r.TASKS, keys)]
    all_rows, obs = [], []
    steps = audit = 0
    cpu = 0.
    with get_context("fork").Pool(workers) as pool:
        for i, (batch, x, n, audits, seconds) in enumerate(pool.imap(trial, jobs), 1):
            steps += n
            audit += audits
            cpu += seconds
            all_rows.extend(batch)
            obs.append(x)
            print(i, len(jobs), len(all_rows), round(monotonic()-start, 1), flush=True)
    save(dest/"trials.csv", all_rows)
    with (dest/"states.npz").open("xb") as f:
        np.savez_compressed(f, x=np.stack(obs))
    tables, choice = score(all_rows, keys)
    for name, rows in tables.items():
        save(dest/(name+".csv"), rows)
    doc = dict(sources=inputs(), quick=quick, decision=choice, workers=workers, steps=steps,
               audit=audit, cpu=cpu, wall=monotonic()-start,
               files={x.name:sha(x) for x in sorted(dest.iterdir())})
    (dest/"receipt.json").write_text(json.dumps(doc,indent=2)+"\n")


def verify(dest=DEST, quick=False):
    doc = r.read(dest/"receipt.json")
    assert doc["sources"]==inputs() and doc["quick"]==quick
    for f, expected in doc["files"].items():
        assert sha(dest/f)==expected
    keys = b.TRAIN[:1] if quick else b.TRAIN
    data = r.rows(dest/"trials.csv")
    stats, choice = score(data, keys)
    assert choice == doc["decision"]
    assert doc["audit"] == sum(int(x["recheck"]) for x in data)
    assert sum(int(x["recheck"])>0 for x in data)==2*len(CANDIDATES)
    commands = 0
    with np.load(dest/"states.npz", allow_pickle=False) as z:
        x = z["x"]
        assert x.shape==(len(keys)*2,413) and x.dtype==np.float32 and np.isfinite(x).all()
        for i, ((s,k), v) in enumerate(group(data).items()):
            assert v[0]["trace"]==chance.practice()[s,k]["trace"]
            assert v[0]["actions"]==chance.practice()[s,k]["actions"]
            before = int(v[0]["tick"])
            if before >= 0:
                commands += before + sum(int(row["steps"])-before for row in v)
                assert chance.range_m(x[i]) <= 1.8
            else:
                commands += int(v[0]["steps"])
                assert not x[i].any()
    assert commands == doc["steps"]
    with TemporaryDirectory() as folder:
        for key, table in stats.items():
            path = Path(folder)/(key+".csv")
            save(path, table)
            assert path.read_bytes()==(dest/path.name).read_bytes()
    print("Verified", len(data), "counterfactual races,", commands, "+", doc["audit"], "commands")
    print(choice)
    return choice


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--run", type=Path)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    if a.run:
        run(a.run, a.workers, a.quick)
    verify(a.run or DEST, a.quick)
