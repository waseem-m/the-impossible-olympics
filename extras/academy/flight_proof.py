"""Recheck both vertical-jump pilot curves and the original Flight School film."""

import argparse
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from academy.checks import read
from academy.cinema import verify_film
from academy.environment import HOME, OUT
from academy.exam import write
from academy.export import KEYS, params, fingerprint, validate_file
from academy.flight import BEGIN, END, LAND, TOTAL, JumpExam
from academy.pilots import roster, scoreboard
from academy.train import sha
from academy.validate import confirm_numbers
from movies_extra import encode

MARKS = tuple(product((3101, 3102), range(0, 49, 8)))
PILOT = HOME / "evidence/flight"


def export(dest):
    dest.mkdir(parents=True, exist_ok=False)
    sources, weights, records = {}, {}, []
    for seed, mark in MARKS:
        name = f"up-{seed}-{mark}"
        path = OUT / "solo" / f"up-{seed}" / f"{mark}.pt"
        sources[name] = path
        subset = params(path, name)
        weights.update(subset)
        records.append(
            dict(
                section=name,
                seed=seed,
                slot=mark,
                source_sha256=sha(path),
                mean_sha256=fingerprint(subset.values()),
            )
        )
    bundle = dest / "means.npz"
    with bundle.open("xb") as f:
        np.savez_compressed(f, **weights)
    validate_file(bundle, records, sources)
    record = dict(entries=records, library=sha(bundle), trials=sha(OUT / "popquiz.csv"))
    with (dest / "manifest.json").open("x") as f:
        json.dump(record, f, indent=2)
        f.write("\n")


def repeat(folder, temp, workers):
    manifest = json.loads((folder / "manifest.json").read_text())
    bundle = folder / "means.npz"
    assert sha(bundle) == manifest["library"]
    rows = manifest["entries"]
    assert tuple((r["seed"], r["slot"]) for r in rows) == MARKS
    validate_file(bundle, rows)
    originals = {}
    with np.load(bundle, allow_pickle=False) as arrays:
        for r in rows:
            seed, slot = r["seed"], r["slot"]
            assert r["section"] == f"up-{seed}-{slot}"
            originals[seed, slot] = r["source_sha256"]
            path = temp / "solo" / f"up-{seed}" / f"{slot}.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({k: torch.from_numpy(arrays[r["section"] + "/" + k]) for k in KEYS}, path)
    for r in read(HOME / "evidence/prep.csv"):
        if r["group"] == "solo" and r["arm"] == "up":
            seed = int(r["seed"])
            assert (originals[seed, 0], originals[seed, 48]) == (r["init"], r["updated"])

    # Only the paths in the temporary directory are opened. The historical
    # roster fixes all keys and their order, even for the failed attempts.
    jobs = [(temp / path.relative_to(OUT), task, key) for path, task, key in roster("popquiz")]
    assert len(jobs) == 336
    write(temp / "popquiz", jobs, workers)
    assert sha(temp / "popquiz.csv") == manifest["trials"]
    expected = [r for r in read(HOME / "evidence/pilots.csv") if r["set"] == "popquiz"]
    for row, computed in zip(expected, scoreboard("popquiz", temp), strict=True):
        confirm_numbers(row, computed)

    movie = JumpExam(temp)
    # The original credits identify the full training checkpoint. Temporary
    # inference-only files have different serialization and no critic.
    for tape in movie.proof:
        tape["sha"] = originals[tape["seed"], tape["slot"]]
    proof = SimpleNamespace(
        name="Flight_School",
        total=TOTAL,
        beats=[(0, "intro"), (BEGIN, "go"), (LAND, "end"), (END, "intro")],
        evidence=dict(tapes=movie.proof, rates=movie.rates),
    )
    return movie, proof


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--export", type=Path, help="Create a new library from the local pilot archive")
    mode.add_argument("--library", type=Path, default=PILOT)
    p.add_argument(
        "--verify", type=Path, default=HOME / "films", help="Location of the original film"
    )
    p.add_argument("--render", type=Path, help="Optional fresh folder for re-encoding the movie")
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    if a.workers < 1:
        p.error("Choose a positive number of workers")
    if a.export:
        export(a.export)
    with TemporaryDirectory() as tmp:
        movie, proof = repeat(a.export or a.library, Path(tmp), a.workers)
        verify_film(proof, a.verify)
        if a.render:
            a.render.mkdir(parents=True, exist_ok=False)
            encode(
                proof.name,
                proof.total,
                movie.frame,
                proof.beats,
                destination=a.render,
                evidence=proof.evidence,
            )
            verify_film(proof, a.render)
