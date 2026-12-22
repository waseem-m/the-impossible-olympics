"""Bind every deployment to immutable actor bytes, lineage and opportunity set."""

import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import io
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from . import courses as c, history
from .files import (
    ACADEMY,
    CLINIC,
    EARLY,
    KEYS,
    LATE,
    MEM,
    MID,
    OUT,
    SLOT,
    SOURCE,
    SPRING,
    TEACH,
    data,
    deps,
    digest,
    dump,
    install,
    local,
    mean_shape,
    read,
    sha,
    table,
    weight,
)

deps()
from academy.timetable import ARMS

A = tuple(range(3301, 3317))
M = tuple(range(4101, 4117))
CORE = ("direct", "progressive", "plain", "coach", "recent", "review", "late")
LONG = ("direct", "progressive", "plain", "extended", "coach", "extended-coach")
PRACTICE = tuple(range(86426, 86434))
PARTS = ("academy", "specialist", "clinic", "rematch", "memory", "double")
BANK = OUT / "bank"
VED = TEACH / "teacher/evidence"
SEED_COST = 262144
torch.set_num_threads(1)


def label(group, method, seed):
    return f"{group}.{method}.{seed}"


def register(w, view):
    if w is None:
        assert view.startswith("program:")
        return dict(actor=digest(view), mean="", inputs=413, hidden=64, parameters="composite", std=0)
    inputs, h, n = mean_shape(w)
    assert h == 64
    assert (
        view == "academy"
        and inputs == 64
        or view.startswith("clinic:")
        and inputs == 477
        or view.startswith("spring:")
        and inputs in (33, 99, 269, 413)
    )
    raw = [w[k].detach().cpu().numpy().copy() for k in KEYS]
    has_std = "log_std" in w
    mean = hashlib.sha256(b"".join(a.tobytes() for a in raw)).hexdigest()
    if has_std:
        raw.append(w["log_std"].detach().cpu().numpy().copy())
        assert raw[-1].shape == (6,)
    assert all(p.dtype == np.float32 and np.isfinite(p).all() for p in raw)
    packed = io.BytesIO()
    np.savez_compressed(packed, *raw)
    payload = packed.getvalue()
    uid = hashlib.sha256(view.encode() + payload).hexdigest()
    install(BANK / (uid + ".npz"), payload)
    return dict(actor=uid, mean=mean, inputs=inputs, hidden=h, parameters=n, std=int(has_std))


def row(
    group,
    method,
    seed,
    mark,
    view,
    w,
    source,
    base,
    increment,
    unit,
    root,
    *,
    teacher=0,
    source_hash=None,
    updates="",
    cpu="",
    wall="",
    queries="",
    target="",
    search=True,
    external=False,
):
    return dict(
        group=group,
        method=method,
        seed=int(seed),
        run=label(group, method, seed),
        mark=int(mark),
        root=root,
        view=view,
        **register(w, view),
        origin=local(source),
        source_sha=source_hash or sha(source),
        parent=base,
        additional=increment,
        decisions=base + increment,
        target=target,
        unit=unit,
        updates=updates,
        cpu=cpu,
        wall=wall,
        external=int(external),
        teacher_cost=teacher,
        queries=queries,
        searchable=int(search),
    )


def curricula(part):
    if part == "academy":
        seeds, arms, grid = A, ARMS, c.GRID
    elif part == "memory":
        seeds, arms, grid = M, CORE, c.GRID
    else:
        assert part == "double"
        seeds, arms, grid = M[:4], LONG, c.DOUBLE
    for s in seeds:
        initial = set()
        for a in arms:
            folder = "long" if part == "double" else ("field" if a in CORE[:2] else "study")
            p = (ACADEMY if part == "academy" else MEM / "results/memory" / folder) / f"{a}-{s}"
            r = read(p / "complete.json")
            setup = read(p / "setup.json")
            opt = setup["settings"]
            assert opt["seed"] == s and len(setup["order"]) == grid[-1]
            assert all(
                opt[k] == v
                for k, v in dict(
                    n_steps=128,
                    n_epochs=7,
                    batch_size=256,
                    gamma=0.993,
                    gae_lambda=0.965,
                    clip_range=0.2,
                    normalize_advantage=False,
                ).items()
            )
            if part == "academy":
                assert r["final"] == sha(p / "384.pt")
            else:
                assert r["setup"] == sha(p / "setup.json") and r["log"] == sha(p / "progress.csv")
                assert r.get("optimizer", r.get("optimizer_steps")) == grid[-1] * 896
            counts = r.get("decisions", r.get("decision_counts", r.get("counts")))
            assert sum(counts.values()) == grid[-1] * SLOT
            assert counts["race"] == setup["order"].count("race") * SLOT
            initial.add(sha(p / "0.pt"))
            for k in grid:
                f = p / f"{k}.pt"
                stamp = sha(f)
                if part != "academy":
                    assert r["marks"][str(k)] == stamp
                yield row(
                    part,
                    a,
                    s,
                    k,
                    "academy",
                    weight(f),
                    f,
                    0,
                    k * SLOT,
                    "slot",
                    f"init-{s}",
                    source_hash=stamp,
                    updates=k * 896,
                    target=setup["order"][:k].count("race") * SLOT,
                    cpu=r.get("cpu", "") if k == grid[-1] else "",
                    wall=r.get("wall", r.get("seconds", "")) if k == grid[-1] else "",
                )
        assert len(initial) == 1, (s, initial)


def specialist():
    history.replay()
    segments = {r["name"]: r for r in history.stages()}
    for i in (*c.GRID, *c.EXTRA):
        lab, k = c.spring_step(i)
        phase = segments[lab]
        file = (SPRING if lab == "cadence/long" else SOURCE / lab) / f"{k}.pt"
        delta = k * phase["decisions_per_round"]
        assert phase["origin"] + delta == i * SLOT
        yield row(
            "spring",
            "career",
            11821,
            i,
            "spring:" + lab,
            weight(file),
            file,
            phase["origin"],
            delta,
            "slot",
            "bound/six-11821",
            target=0,
            updates=phase["optimizer_steps"] * k // phase["round"],
        )


def clinic():
    for study, seeds in (
        ("adviser", A[:2]),
        ("paired", A[4:]),
        ("entry-adviser", A[:2]),
        ("entry-paired", A[4:]),
        ("approach", A[:2]),
    ):
        supervised = study != "approach"
        entry = study.startswith("entry-")
        if entry:
            variants = [(s, "query-original") for s in ("direct", "fresh")]
        elif supervised:
            modes = ("original", "preview", "full") if study == "adviser" else ("original", "preview")
            variants = [("academy", f"{u}-{v}") for u, v in product(("query", "demo"), modes)]
        else:
            variants = [
                ("academy", v + d) for v, d in product(("original", "preview", "full"), ("", "-line"))
            ]
        for s, (parent, method) in product(seeds, variants):
            p = CLINIC / "results/clinic" / study / f"{parent}-{s}-{method}"
            r, setup = read(p / "complete.json"), read(p / "setup.json")
            assert sha(p / "setup.json") == r["setup"] and sha(p / "progress.csv") == r["log"]
            assert (setup["source"], setup["parent"], setup["arm"]) == (parent, s, method)
            base = MID if parent != "fresh" else 0
            assert setup["proof"]["decisions"] == base
            assert r["steps"] == (SEED_COST if supervised else SLOT * 32)
            for k in (0, 4, 8, 16, 32) if supervised else (0, 16, 32):
                f = p / f"{k}.pt"
                assert sha(f) == r["marks"][str(k)]
                yield row(
                    study,
                    parent + "-" + method,
                    s,
                    k,
                    "clinic:" + setup["mode"],
                    weight(f),
                    f,
                    base,
                    r["steps"] * k // 32,
                    "round" if supervised else "slot",
                    f"init-{s}",
                    teacher=EARLY if supervised else 0,
                    external=supervised,
                    updates=r["optimizer"] * k // 32,
                    queries=r.get("queries", 0) * k // 32,
                    cpu=r["cpu"] if k == 32 else "",
                    wall=r["seconds"] if k == 32 else "",
                )


def dual():
    from teacher import assembly

    OUT.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=OUT) as tmp:
        heads = assembly.students(assembly.HERE, Path(tmp))
        path = assembly.HERE / "training.json"
        fits = read(path)["fits"]
        for s, a in product(assembly.GROUP, assembly.ARMS):
            w = weight(heads[(s, a)][0])
            meta = next((v for v in fits if v["seed"] == s and f'{v["collection"]}-{v["fit"]}' == a), {})
            yield row(
                "dual",
                a,
                s,
                0,
                "academy",
                w,
                path,
                MID + SEED_COST,
                meta.get("rows", 0),
                "static-retraining",
                f"init-{s}",
                teacher=EARLY,
                external=True,
                queries=SEED_COST,
                updates=meta.get("updates", 0),
                cpu=meta.get("cpu", ""),
                wall=meta.get("seconds", ""),
                search=False,
            )


def rematch():
    from teacher import rematch as r

    path = r.PUBLIC / "students.npz"
    actors = r.load(r.PUBLIC)
    budgets = {"early": EARLY, "late": LATE}
    proofs = {
        f'{p["init"]}-{p["method"]}-{p["seed"]}': p for p in read(r.PUBLIC / "receipt.json")["studies"]
    }
    assert tuple(r.SEEDS) == PRACTICE
    for age, method, s in r.CASES:
        name = f"{age}-{method}"
        key = f"{name}-{s}"
        p = proofs[key]
        for k in (0, 1):
            yield row(
                "rematch",
                name,
                s,
                k,
                "spring:cadence/long",
                actors[key if k else age],
                path,
                budgets[age],
                k * SLOT,
                "endpoint",
                "bound/six-11821",
                updates=384 * k,
                queries=p["guides"] * k,
                target=k * SLOT,
                cpu=p["cpu"] if k else "",
                wall=p["seconds"] if k else "",
            )


@lru_cache(1)
def menu():
    from teacher import opening_test as ot

    promoted = ot.promoted()
    assert promoted is not None
    return ot, ot.listing(False, promoted), ot.policies(False, promoted)


def programs():
    ot, listing, _ = menu()
    stride = read(VED / "stride/receipt.json")
    launches = read(VED / "openings/receipt.json")
    # The opening learner uses only a prefix. Charge the rest of each
    # simulated teacher trajectory as well, even where no label was consumed.
    exposure = Counter()
    for rec in data(VED / "open-practice/practice.csv"):
        exposure[int(rec["rep"])] += int(rec["steps"])
    for m, j in listing:
        seed = 0 if j == "" else int(j)
        k = 0 if j == "" else int(stride["fits"][seed]["collected"])
        extra = exposure[seed] if m.startswith("learn-") else 0
        if extra:
            assert extra >= int(launches["entries"][seed]["used"])
        yield row(
            "opening",
            m,
            seed,
            0,
            f"program:{m}:{seed}",
            None,
            VED / "open-exam/receipt.json",
            EARLY if m == "early" else LATE,
            k + extra,
            "composite",
            "bound/six-11821",
            updates=(stride["updates"] if k else 0) + (launches["steps"] if extra else 0),
            search=False,
        )


def rows(part):
    if part in ("academy", "memory", "double"):
        yield from curricula(part)
    elif part == "specialist":
        yield from specialist()
    elif part == "rematch":
        yield from rematch()
        yield from programs()
    elif part == "clinic":
        yield from clinic()
        yield from dual()
    elif part == "controls":
        from .controls import entries

        yield from entries()
    elif part == "replication":
        from .replication import entries

        yield from entries()
    else:
        raise KeyError(part)


def index_path(part):
    # Keep the first preflight's development metadata, including its separate
    # prefix-only accounting of the opening study, in its original location.
    return OUT / "inventory" / (("rematch-full" if part == "rematch" else part) + ".csv")


def publish(part):
    stamp = c.verify()
    roster = list(rows(part))
    assert len({(r["run"], r["mark"]) for r in roster}) == len(roster)
    dest = index_path(part)
    table(dest, roster)
    runs = {r["run"]: r["group"] for r in roster}
    tally = Counter(runs.values())
    dump(dest.with_suffix(".json"), dict(study=stamp, roster=sha(dest), groups=tally, rows=len(roster)))
    print(part, tally, len(roster), len({r["actor"] for r in roster}), flush=True)


def inventory(parts):
    items = []
    for part in parts:
        f = index_path(part)
        doc = read(f.with_suffix(".json"))
        assert doc["roster"] == sha(f) and doc["study"] == c.verify()
        tmp = data(f)
        assert doc["rows"] == len(tmp)
        items.extend(tmp)
    return items


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("groups", nargs="+")
    for name in p.parse_args().groups:
        publish(name)
