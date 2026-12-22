"""Post-study diagnostic for responses to previously unused command inputs."""

from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from academy.analysis import save
from academy.checks import read
from academy.environment import HOME, OUT, STILL, Lesson
from academy.examine import SEEDS
from academy.export import KEYS, outputs, verify
from academy.signals import KEYS as STARTS
from academy.timetable import ARMS, plan
from academy.train import sha

COLUMNS = {18: "station", 19: "offset", 20: "jump", 21: "countdown"}
DATA = HOME / "evidence"


def signatures(matrix):
    assert matrix.dtype == np.float32 and matrix.shape == (64, 64)
    assert np.isfinite(matrix).all()
    return {name: hashlib.sha256(matrix[:, j].tobytes()).hexdigest() for j, name in COLUMNS.items()}


def initial(file):
    ledger = {(r["arm"], int(r["seed"])): r for r in read(DATA / "confirm-ledger.csv")}
    records = []
    for s in SEEDS:
        path = OUT / "confirm" / f"direct-{s}" / "0.pt"
        digest = sha(path)
        for a in ARMS:
            assert digest == ledger[a, s]["initial"] == sha(OUT / "confirm" / f"{a}-{s}" / "0.pt")
        w = torch.load(path, weights_only=True, map_location="cpu")[KEYS[0]].numpy()
        assert all(np.any(w[:, j]) for j in COLUMNS)
        records.append(dict(seed=s, initial=digest, **signatures(w)))
    save(file, records)


def inputs():
    """Recreate the two observations before the first decision at each command start."""
    lesson = Lesson()
    pairs = {}
    for key in STARTS:
        red = lesson.begin("stand", key)
        green = red.copy()
        green[18:20] = 0
        assert red[18] == 1 and np.flatnonzero(red != green).tolist() == [18]
        pairs[key] = red, green
    return pairs


def compare(file):
    original = read(file)
    assert [int(r["seed"]) for r in original] == list(SEEDS)
    init = {int(r["seed"]): r for r in original}
    for r in read(DATA / "confirm-ledger.csv"):
        assert r["initial"] == init[int(r["seed"])]["initial"]
    for name in COLUMNS.values():
        assert len({r[name] for r in original}) == len(SEEDS)

    counts = Counter()
    found = set()
    pairs = inputs()
    reported = {
        (r["arm"], int(r["seed"]), int(r["key"])): float(r["change"])
        for r in read(DATA / "signals/starts.csv")
        if int(r["unit"]) == 128
    }
    assert len(reported) == len(SEEDS) * len(ARMS) * len(STARTS)
    nonzero = Counter()
    for library in (HOME / "athletes", HOME / "graduates"):
        verify(library)
        entries = json.loads((library / "manifest.json").read_text())["entries"]
        for row in entries:
            age, a, s = row["unit"], row["arm"], row["seed"]
            if age not in (0, 64, 128):
                continue
            with np.load(library / row["file"], allow_pickle=False) as bundle:
                w = bundle[row["section"] + "/" + KEYS[0]]
                if age == 128:
                    weights = [torch.from_numpy(bundle[row["section"] + "/" + k]) for k in KEYS]
                    for key, (red, green) in pairs.items():
                        gap = float(abs(outputs(weights, red) - outputs(weights, green)).mean())
                        assert abs(gap - reported.pop((a, s, key))) < 1e-8
                        nonzero[a] += int(gap > 0)
            actual = signatures(w)
            lessons = set(plan(a, s)[:age])
            assert (s, a, age) not in found
            found.add((s, a, age))
            for j, name in COLUMNS.items():
                # A lesson can enable a feature before it ever changes a weight.
                # Only require equality in the converse, identically zero, case.
                active = bool(lessons.intersection(STILL if j < 20 else ("up",)))
                unchanged = actual[name] == init[s][name]
                if not active:
                    assert unchanged and np.any(w[:, j]), (s, a, age, name)
                counts[age, name, active, unchanged] += 1

    assert found == {
        (s, a, u) for s in SEEDS for a in ARMS for u in ((0, 64, 128) if s == SEEDS[0] else (64, 128))
    }
    assert not reported
    print("Nonzero first-action differences out of", len(STARTS) * len(SEEDS), dict(nonzero))
    for age in (64, 128):
        for name in COLUMNS.values():
            print(
                age,
                name,
                "unchanged among unused",
                counts[age, name, False, True],
                "changed among enabled",
                counts[age, name, True, False],
                "unchanged among enabled",
                counts[age, name, True, True],
            )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--archive", type=Path, help="Write fresh signatures from the training archive")
    mode.add_argument("--verify", type=Path, default=DATA / "cue-initial.csv")
    args = parser.parse_args()
    if args.archive:
        initial(args.archive)
    compare(args.archive or args.verify)
