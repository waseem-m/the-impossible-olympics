"""Compact mean actors for the Live Arena, exam replay and the audience challenge."""
import argparse
from contextlib import contextmanager
import csv
import gzip
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from academy.analysis import save
from academy.export import KEYS, fingerprint, params, validate_file, verify
from academy.train import SLOT, sha
from academy.umpire import verify_policy
from memory import extension, records, races
from memory.extension import FIELD, SEEDS, EXAM

HERE = Path(__file__).resolve().parent
LIBRARY = HERE / "athletes"
AGES = (128, 64, 28, 4)
TITLES = {a: a.title() for a in FIELD}


def name(arm, s, u):
    return f"MC {TITLES[arm]} {s} u{u:03}"


def sections(folder):
    data = json.loads((folder / "manifest.json").read_text())
    assert data["group"] == "memory" and data["version"] == "arena-1"
    lookup = {(r["arm"],r["seed"],r["unit"]): r for r in data["entries"]}
    assert len(lookup) == len(data["entries"])
    return lookup


def write_one(target, seed, roster):
    """roster supplies (arm, unit, path, digest) records. Export no stochastic scales."""
    archive = f"means-{seed}.npz"
    arrays, data, sources = {}, [], {}
    for a, u, path, digest in roster:
        assert sha(path) == digest
        section = f"memory-{a}-{seed}-u{u:03}"
        assert section not in sources
        own = params(path, section)
        sources[section] = path
        arrays.update(own)
        data.append(dict(name=name(a,seed,u), group=f"MC {TITLES[a]} {seed}", age=f"Unit {u} of 128",
                         like="academy", arm=a, unit=u, slot=3*u, decisions=u*3*SLOT, seed=seed,
                         file=archive, section=section, source_sha256=digest,
                         mean_sha256=fingerprint(own.values())))
    file = target / archive
    with file.open("xb") as f:
        np.savez_compressed(f, **arrays)
    validate_file(file, data, sources)
    h = sha(file)
    for r in data:
        r["sha256"] = h
    return data


def write(folder, source, marks):
    folder.mkdir(parents=True, exist_ok=False)
    entries = []
    for s in SEEDS:
        roster = [(a, u, extension.directory(source, a) / f"{a}-{s}/{3*u}.pt", marks[s, a][str(3*u)])
                  for a in FIELD for u in AGES]
        entries += write_one(folder, s, roster)
    index = dict(group="memory", version="arena-1", entries=entries)
    (folder / "manifest.json").write_text(json.dumps(index, indent=2)+"\n")


@contextmanager
def unpack(folder, index, arms, seed, units):
    """Restore the six tensors the examiner expects. No pickle deserialization of the NPZ."""
    with TemporaryDirectory() as tmp:
        paths = {}
        for a in arms:
            for u in units:
                r = index[a, seed, u]
                src = folder / r["file"]
                assert src.parent == folder and sha(src) == r["sha256"]
                with np.load(src, allow_pickle=False) as z:
                    weights = {k: z[r["section"] + "/" + k] for k in KEYS}
                assert fingerprint(weights.values()) == r["mean_sha256"]
                dest = Path(tmp) / f"{a}-{seed}-{u}.pt"
                torch.save({k: torch.from_numpy(w) for k,w in weights.items()}, dest)
                paths[a,u] = dest
        yield paths


def validate(folder):
    races.check(extension.OUTPUT, records.BASE)
    verify(folder)
    by_key = sections(folder)
    marks = {}
    for d in (records.BASE, extension.OUTPUT):
        for r in json.loads((d / "marks.json").read_text()):
            marks[r["seed"],r["arm"]] = r["marks"]
    assert set(by_key) == {(a,s,u) for s in SEEDS for a in FIELD for u in AGES}
    for (a,s,u), r in by_key.items():
        assert r["name"] == name(a,s,u) and r["like"] == "academy"
        assert r["decisions"] == u*3*SLOT and r["slot"] == 3*u
        assert r["source_sha256"] == marks[s,a][str(u*3)]
    return by_key


def replay(folder, dest, workers):
    """Replay every graduation race with native geometry checks at all 2 ms endpoints."""
    actors = validate(folder)
    scores = {(s, a): [] for s in SEEDS for a in FIELD}
    for directory in (records.BASE, extension.OUTPUT):
        with gzip.open(directory / "exams.csv.gz", "rt") as f:
            for r in csv.DictReader(f):
                if r["skill"] == "race" and int(r["unit"]) == 128:
                    scores[int(r["seed"]), r["arm"]].append(r)
    for group in scores.values():
        assert [int(r["key"]) for r in group] == list(EXAM)
    dest.mkdir(parents=True, exist_ok=False)
    totals, issues = [], []
    with get_context("fork").Pool(workers) as pool:
        for s in SEEDS:
            with unpack(folder, actors, FIELD, s, [128]) as restored:
                jobs = [(s, a, restored[a,128], EXAM, scores[s,a], actors[a,s,128]["mean_sha256"])
                        for a in FIELD]
                for row, diff in pool.map(verify_policy, jobs):
                    totals.append(row)
                    issues.extend(diff)
            print(s, "policies", len(totals), "discrepancies", len(issues), flush=True)
    save(dest / "geometry.csv", totals)
    (dest / "differences.json").write_text(json.dumps(issues, indent=2)+"\n")
    assert len(totals) == len(scores)
    assert all(r["starts"] == len(EXAM) and r["bars"] == 3*len(EXAM) for r in totals)
    assert not any(r["terminal_differences"] or r["pass_differences"] or
                   r["jump_differences"] or r["hit_differences"] for r in totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=LIBRARY)
    p.add_argument("--source", type=Path)
    p.add_argument("--audit", type=Path)
    p.add_argument("--workers", type=int, default=7)
    args = p.parse_args()
    if args.source:
        marks = records.verify(records.BASE)
        for row in json.loads((extension.OUTPUT / "marks.json").read_text()):
            marks[row["seed"],row["arm"]] = row["marks"]
        write(args.folder, args.source, marks)
    if args.audit:
        replay(args.folder, args.audit, args.workers)
    else:
        validate(args.folder)
