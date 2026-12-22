"""Finite validation, lock and evaluation stages. Data shards resume by hash."""

from argparse import ArgumentParser
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from itertools import groupby
import json
from multiprocessing import get_context
from pathlib import Path
import time
import traceback
import numpy as np

from archive_store import bind, GIB
from . import courses as c, catalog, preflight, judging, priority
from .files import OUT, data, digest, dump, read, sha, table

PLAN = {"main": catalog.PARTS, "controls": ("controls",), "replication": ("replication",)}
TABLES = (
    "actor",
    "panel",
    "key",
    "draw",
    "success",
    "prefix",
    "metres",
    "status",
    "stop",
    "finish",
    "fall",
    "hit",
    "jumps",
    "actions",
    "trace",
    "solver_stop",
    "boundary_fall",
    "solver_hit",
    "commands",
    "early_ticks",
    "fall_mismatch",
    "endpoint2",
    "endpoint8",
    "native",
    "sweep",
    "mm",
    "strict",
)
EXPECTED = dict(
    academy=112,
    memory=112,
    double=24,
    spring=1,
    rematch=64,
    opening=39,
    paired=48,
    adviser=12,
    approach=12,
    **{"entry-adviser": 4, "entry-paired": 24},
    dual=72,
)
_REF = {}


def namespace():
    return digest(dict(rules=preflight.verify(), engine=sha(Path(__file__))))


def reference(section):
    phase = "final" if section == "noise" else section
    rows = preflight.reference(phase)
    table(OUT / "fingerprints" / (phase + ".csv"), rows)
    return {
        (r["panel"], r["key"]): {k: v for k, v in r.items() if k not in ("panel", "key")} for r in rows
    }


def blocks(section):
    if section in ("development", "validation", "confirm"):
        return [(section, [(n, k, -1) for n, k in c.trials(section)])]
    if section == "noise":
        return [
            (f"{n}-{d}", [(n, c.BASE["final"] + i, d) for i in range(24)])
            for n in c.PANELS
            for d in (0, 1)
        ]
    assert section == "final"
    return [
        (f"{n}-{i}", [(n, c.BASE["final"] + k, -1) for k in range(i, i + 32)])
        for n in c.PANELS
        for i in (0, 32, 64)
    ]


def unique(records):
    roster = {}
    for a in records:
        old = roster.setdefault(a["actor"], a)
        assert old["view"] == a["view"] and old["mean"] == a["mean"]
    return roster


def samples(path, uid, keys):
    rows = data(path)
    assert len(rows) == len(keys)
    for r, (p, k, d) in zip(rows, keys, strict=True):
        assert tuple(r) == TABLES and r["actor"] == uid
        assert (r["panel"], int(r["key"]), int(r["draw"])) == (p, k, d)
        assert int(r["success"]) == int(r["status"] == "pass") == int(bool(r["finish"]))
        assert 0 <= int(r["prefix"]) <= 3 and 0 < int(r["stop"]) <= int(r["solver_stop"]) <= 6000
        assert all(len(r[x]) == 64 for x in ("trace", "actions"))
    return rows


def execute(job):
    section, actor, path, keys = job
    priority.guard()
    before = time.process_time()
    if not path.exists():
        rows = [
            judging.certified(actor, p, k, d, _REF[p, k], final=section in ("final", "noise"))
            for p, k, d in keys
        ]
        assert tuple(rows[0]) == TABLES
        table(path, rows)
    records = samples(path, actor["actor"], keys)
    return (
        str(path.name),
        sha(path),
        len(records),
        sum(int(v["commands"]) for v in records),
        round(time.process_time() - before, 6),
    )


def path_for(ns, section, block, uid):
    return OUT / "trials" / ns / section / block / (uid + ".csv.gz")


def jobs_for(ns, section, actors):
    for block, keys in blocks(section):
        for uid, a in actors.items():
            yield section, a, path_for(ns, section, block, uid), keys


def collect(ns, section, actors):
    for phase, a, p, keys in jobs_for(ns, section, actors):
        yield from samples(p, a["actor"], keys)


def recorded(name, section, actors, ns):
    doc = read(OUT / "complete" / ns / f"{name}-{section}.json")
    assert doc["namespace"] == ns and doc["actors"] == sorted(actors)
    entries = {}
    for _, _, path, _ in jobs_for(ns, section, actors):
        entries[str(path.relative_to(OUT / "trials" / ns))] = sha(path)
    assert doc["shards"] == entries
    return doc


def batch(name, section, actors, workers, ns):
    global _REF
    assert actors and 1 <= workers <= 20 and ns == namespace()
    assert bind(OUT / "trials", expected=GIB // 2) == OUT / "trials"
    priority.guard()
    _REF = reference(section)
    jobs = list(jobs_for(ns, section, actors))
    started = time.monotonic()
    log = OUT / "costs" / ns / f"{name}-{section}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    commits = {}
    size = cmds = 0
    for attempt in range(2):
        todo = [j for j in jobs if j[2] not in commits]
        try:
            with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
                todo = {pool.submit(execute, j): j[2] for j in todo}
                with log.open("a", buffering=1) as f:
                    for task in as_completed(todo):
                        path = todo[task]
                        stem, h, n, steps, cpu = task.result()
                        assert path.name == stem and path not in commits
                        commits[path] = h
                        size += n
                        cmds += steps
                        wall = round(time.monotonic() - started, 2)
                        f.write(
                            json.dumps(
                                [
                                    str(path.relative_to(OUT / "trials" / ns)),
                                    h,
                                    n,
                                    steps,
                                    cpu,
                                    wall,
                                    attempt,
                                ]
                            )
                            + "\n"
                        )
                        if len(commits) % 100 == 0 or len(commits) == len(jobs):
                            print(
                                name,
                                section,
                                len(commits),
                                len(jobs),
                                size,
                                "attempts",
                                wall,
                                "seconds",
                                flush=True,
                            )
            break
        except BrokenProcessPool:
            traceback.print_exc()
            if attempt:
                raise
            workers = max(1, workers // 2)
            priority.guard()
    assert len(commits) == len(jobs) and ns == namespace()
    proof = dict(
        namespace=ns,
        actors=sorted(actors),
        section=section,
        rows=size,
        decisions=cmds,
        shards={str(path.relative_to(OUT / "trials" / ns)): v for path, v in commits.items()},
    )
    dump(OUT / "complete" / ns / f"{name}-{section}.json", proof)
    return proof


def curves(records, totals):
    """Pure selection. No filesystem, no final or confirmation labels."""
    roles = []
    info = []
    for run, block in groupby(
        sorted(records, key=lambda r: (r["run"], int(r["decisions"]))), key=lambda r: r["run"]
    ):
        fits = list(block)
        group = fits[0]["group"]

        def add(which, item):
            roles.append(dict(role=which, **item))

        add("last", fits[-1])
        if not int(fits[0]["searchable"]):
            assert len(fits) == 1
            continue

        def consider(name, subset):
            x = np.array([int(r["decisions"]) for r in subset])
            assert len(x) >= 2 and np.all(np.diff(x) > 0)
            y = np.array([totals[r["actor"]] for r in subset])
            assert min(y) >= 0 and max(y) <= 24
            top = int(y.argmax())
            auc = float(np.sum(np.diff(x) * (y[:-1] + y[1:]) / 2) / (24 * (x[-1] - x[0])))
            add(name, subset[top])
            info.append(
                dict(
                    run=run,
                    series=name,
                    start=x[0],
                    stop=x[-1],
                    chances=len(x),
                    val_starts=24,
                    selected=x[top],
                    selected_passes=y[top],
                    endpoint_passes=y[-1],
                    area=round(auc, 9) if len(x) > 2 else "",
                    chord=round(auc, 9) if len(x) == 2 else "",
                )
            )

        if group in ("academy", "memory", "double", "spring"):
            marks = {int(a["mark"]): a for a in fits}
            add("matched", marks[384])
            consider("best9", [marks[k] for k in c.DOUBLE if k <= 384])
            if group == "double":
                consider("best2x", fits)
            else:
                consider("best", [marks[k] for k in c.GRID])
            if group == "spring":
                add("early", marks[424])
                consider("extended", fits)
        else:
            add("parent", fits[0])
            consider("best", fits)
            if len(fits) == 5:
                consider("shared3", [fits[j] for j in (0, 3, 4)])
    return roles, info


def select(name, ns):
    records = catalog.inventory(PLAN[name])
    if name == "main":
        counts = Counter({a["run"]: a["group"] for a in records}.values())
        assert counts == EXPECTED, counts
    actors = unique(a for a in records if int(a["searchable"]))
    proof = recorded(name, "validation", actors, ns)
    per = defaultdict(Counter)
    for r in collect(ns, "validation", actors):
        per[r["actor"]][r["panel"]] += int(r["success"])
    totals = {k: sum(v.values()) for k, v in per.items()}
    roles, info = curves(records, totals)
    d = OUT / "locks" / ns / name
    table(
        d / "validation.csv",
        [
            dict(
                **a,
                standard=per[a["actor"]]["standard"],
                shifted=per[a["actor"]]["shifted"],
                passes=totals[a["actor"]],
            )
            for a in records
            if int(a["searchable"])
        ],
    )
    table(d / "curves.csv", info)
    table(d / "participants.csv", roles)
    stamp = dict(
        namespace=ns,
        inputs=digest(records),
        validation=digest(proof),
        analysis=sha(Path(__file__)),
        manifest={p.name: sha(p) for p in d.glob("*.csv")},
    )
    dump(d / "selection.json", stamp)
    print("Sealed", name, len(roles), "roles", len(unique(roles)), "actors", digest(stamp), flush=True)


def locked(name, ns):
    path = OUT / "locks" / ns / name
    stamp = read(path / "selection.json")
    assert stamp["namespace"] == ns == namespace() and stamp["analysis"] == sha(Path(__file__))
    for p, h in stamp["manifest"].items():
        assert sha(path / p) == h
    assert stamp["inputs"] == digest(catalog.inventory(PLAN[name]))
    assert stamp["validation"] == digest(read(OUT / "complete" / ns / (name + "-validation.json")))
    return data(path / "participants.csv")


def deterministic(name, ns):
    return unique(locked(name, ns))


def stochastic(ns):
    entries = locked("main", ns) + locked("controls", ns)
    a = unique(
        r
        for r in entries
        if int(r["std"])
        and (
            (r["group"] == "spring" and r["role"] in ("early", "last"))
            or (r["group"] in ("rematch", "controls") and r["role"] == "last")
        )
    )
    return a


def run(name, phase, n):
    ns = namespace()
    if phase == "validation":
        actors = unique(r for r in catalog.inventory(PLAN[name]) if int(r["searchable"]))
        batch(name, phase, actors, n, ns)
        select(name, ns)
    elif phase == "select":
        select(name, ns)
    elif phase == "final":
        batch(name, phase, deterministic(name, ns), n, ns)
    elif phase == "noise":
        assert name == "controls"
        batch(name, phase, stochastic(ns), n, ns)
    else:
        raise ValueError(phase)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("cohort", choices=tuple(PLAN))
    p.add_argument("action", choices=("validation", "select", "final", "noise"))
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    run(args.cohort, args.action, args.workers)
