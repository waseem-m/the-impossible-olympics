"""All old Academy graduates on the visitor starts, with old-exam leaders flagged before play."""
from argparse import ArgumentParser
from collections import defaultdict
from contextlib import ExitStack
import csv
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

from academy.analysis import save
from academy.examine import SEEDS, ARMS
from academy.environment import HOME
from academy.projection import Students
from clinic.score import evaluate
from clinic.visitor_audit import FRESH
from clinic.visitors import KEYS

STARTS = tuple(KEYS) + tuple(FRESH)


def historical():
    with (HOME / "evidence/summary/cells.csv").open() as f:
        grades = {(r["arm"],int(r["seed"])): int(r["pass"]) for r in csv.DictReader(f)
                  if r["skill"]=="race" and r["unit"]=="128"}
    assert len(grades)==len(SEEDS)*len(ARMS)
    return grades


def leaders():
    old = historical()
    return [(a,s) for a in ARMS for s in SEEDS if old[a,s] == max(old[a,k] for k in SEEDS)]


def one(job):
    a,s,key,path = job
    return evaluate((a,s,"graduate",384,path,key))


def summary(xs):
    groups, old, first = defaultdict(list), historical(), set(leaders())
    for r in xs:
        groups[r["source"], int(r["parent"])].append(r)
    totals = []
    for (a,s), cells in groups.items():
        assert tuple(int(r["key"]) for r in cells) == STARTS
        def passes(batch):
            return sum(int(r["success"]) for r in batch)
        totals.append(dict(arm=a, seed=s, original96=old[a,s], prior_best=int((a,s) in first),
                           visitor48=passes(cells[:48]), fresh96=passes(cells[48:]), all144=passes(cells),
                           one=sum(int(r["prefix"])>=1 for r in cells),
                           two=sum(int(r["prefix"])>=2 for r in cells),
                           contact=sum(int(r["hit"])>=0 for r in cells),
                           fell=sum(int(r["fall"])>=0 for r in cells),
                           sensitive=sum(r["sweep"] == "overlap" for r in cells)))
    return totals


def run(dest, mode, workers):
    selected = leaders()
    order = selected if mode=="leaders" else [(a,s) for s in SEEDS for a in ARMS if (a,s) not in selected]
    if mode=="leaders":
        order.sort(key=lambda pair: 0 if pair[0]=="academy" else 1)
    dest.mkdir(parents=True, exist_ok=False)
    started = monotonic()
    all_rows = []
    student = None
    with get_context("fork").Pool(workers) as pool, ExitStack() as stack:
        for a,s in order:
            if not student or student.seed != s:
                if student:
                    stack.close()
                student = stack.enter_context(Students(seed=s))
            file, _ = student.source(a,128)
            result = list(pool.imap(one, ((a,s,k,file) for k in STARTS), chunksize=4))
            assert len(result)==144
            save(dest / f"{a}-{s}.csv", result)
            total = summary(result)[0]
            print(a,s,"48,96",total["visitor48"],total["fresh96"],round(monotonic()-started,1),flush=True)
            all_rows.extend(result)
    save(dest / "summary.csv", summary(all_rows))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("mode", choices=("leaders","others"))
    p.add_argument("dest", type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    run(a.dest, a.mode, a.workers)
