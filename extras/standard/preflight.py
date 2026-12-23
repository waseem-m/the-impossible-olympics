"""Disjoint engineering probes and checks against previously released trajectories."""

import csv
import gzip
from time import process_time

import mujoco as mj
import numpy as np
import torch

from academy import exam
from academy.projection import digest as poses
from . import courses
from .catalog import inventory
from .files import CLINIC, EXTRAS, HERE, OUT, TEACH, WORK, digest, dump, sha, read, table
from .venue import reset, witness
from .judging import certified
from .priority import guard


def code():
    files = [HERE / (v + ".py") for v in ("catalog", "venue", "judging", "courses", "files", "preflight")]
    files += [
        EXTRAS / name
        for name in (
            "live/models/walker2d.xml",
            "live/actors.py",
            "running.py",
            "academy/environment.py",
            "academy/exam.py",
            "academy/examine.py",
            "academy/umpire.py",
            "measure.py",
            "geometry.py",
            "tools/between.py",
        )
    ]
    files += [CLINIC / "clinic" / name for name in ("visitors.py", "sight.py")]
    files += [TEACH / "teacher" / name for name in ("relay.py", "opening_test.py")]
    return dict(
        env={str(p.parent.name + "/" + p.name): sha(p) for p in files},
        course=courses.verify(),
        torch=str(torch.__version__),
        mujoco=mj.__version__,
        numpy=np.__version__,
    )


def reference(section):
    rows = []
    poses = {}
    initial = {}
    for panel, k in courses.trials(section):
        stamp = witness(reset(panel, k))
        assert stamp["qv"] == poses.setdefault(k, stamp["qv"])
        assert stamp["initial"] == initial.setdefault(k, stamp["initial"])
        rows.append(dict(panel=panel, key=k, **stamp))
    assert len({r["mechanics"] for r in rows}) == len({r["collisions"] for r in rows}) == 1
    assert len({r["qv"] for r in rows}) == courses.COUNT[section]
    assert len({r["model"] for r in rows}) == len({courses.bars(r["panel"], r["key"]) for r in rows})
    return rows


def historical():
    records = inventory(("specialist", "academy", "clinic", "rematch"))
    probes = []

    def select(group, method, seed, mark):
        (p,) = [
            d
            for d in records
            if d["group"] == group
            and d["method"] == method
            and int(d["seed"]) == seed
            and int(d["mark"]) == mark
        ]
        return p

    def replay(p, ref, panel="standard"):
        key = int(ref["key"])
        r = certified(p, panel, key, final=False, force=True)
        for k in ("trace", "success", "stop", "status", "actions"):
            if ref.get(k):
                assert str(r[k]) == str(ref[k]), (p["run"], k, r[k], ref[k])
        probes.append(
            dict(
                run=p["run"],
                mark=p["mark"],
                panel=panel,
                key=key,
                trace=r["trace"],
                actions=r["actions"],
                success=r["success"],
                native=r["native"],
            )
        )

    def old(path, **conditions):
        with gzip.open(path, "rt") as f:
            return next(
                r for r in csv.DictReader(f) if all(r[k] == str(v) for k, v in conditions.items())
            )

    for panel, skill in (("standard", "race"), ("shifted", "tour")):
        p = select("academy", "direct", 3301, 384)
        k = courses.BASE["development"]
        row, _, e = exam.trial(WORK / p["origin"], skill, k)
        replay(p, dict(row, trace=poses(e.trace[: row["stop"] + 1])), panel)
    for mark in (0, 144, 192, 216, 240):
        p = select("spring", "career", 11821, mark)
        r = certified(p, "novel", courses.BASE["development"], force=True)
        probes.append(
            dict(
                run=p["run"],
                mark=mark,
                panel="novel",
                key=r["key"],
                trace=r["trace"],
                actions=r["actions"],
                success=r["success"],
                native=r["native"],
            )
        )

    base = CLINIC / "clinic/evidence"
    for k in (0, 960, 1280, 1792):
        p = select("spring", "career", 11821, 264 + k // 8)
        replay(p, old(base / "budget/specialist.csv.gz", check=k))
    for m in ("query-original", "demo-preview"):
        p = select("paired", "academy-" + m, 3305, 32)
        replay(p, old(base / "paired/starts.csv.gz", parent=3305, arm=m, mark=32))
    for m in ("late-ppd", "early-anchor"):
        p = select("rematch", m, 86426, 1)
        replay(
            p,
            old(
                TEACH / "teacher/evidence/rematch-exam/attempts.csv.gz", method=m, rep=86426, skill="tour"
            ),
            "shifted",
        )
    for m in ("learn-500", "kick"):
        p = select("opening", m, 0, 0)
        replay(
            p, old(TEACH / "teacher/evidence/open-exam/attempts.csv.gz", method=m, rep=0, skill="race")
        )
    return probes


def main():
    guard()
    start = process_time()
    rows = reference("development")
    for r in rows:
        stamp = witness(reset(r["panel"], r["key"]))
        assert all(r[k] == v for k, v in stamp.items())
    probes = historical()
    dest = OUT / "checks" / digest(code())
    table(dest / "development.csv", rows)
    table(dest / "probes.csv", probes)
    dump(dest / "seal.json", dict(setup=code(), files={p.name: sha(p) for p in dest.glob("*.csv")}))
    print(
        "Checked",
        len(rows),
        "resets and",
        len(probes),
        "deployments in",
        round(process_time() - start, 2),
        "CPU seconds",
    )


def verify():
    proof = code()
    dest = OUT / "checks" / digest(proof)
    seal = read(dest / "seal.json")
    assert seal["setup"] == proof and len(seal["files"]) == 2
    for p, h in seal["files"].items():
        assert sha(dest / p) == h
    return digest(seal)


if __name__ == "__main__":
    main()
