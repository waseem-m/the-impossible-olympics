"""Share deterministic mean policies, without optimizer, critic or replay state."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import numpy as np
import torch

from actors import actor
from academy.environment import OUT, HOME
from academy.replay import NAMES, WEEKS
from academy.timetable import ARMS, snapshots, schedule
from academy.train import SLOT, sha

KEYS = tuple(
    f"{layer}.{param}"
    for layer in ("mlp_extractor.policy_net.0", "mlp_extractor.policy_net.2", "action_net")
    for param in ("weight", "bias")
)
SHAPES = ((64, 64), (64,), (64, 64), (64,), (6, 64), (6,))
PUBLIC_SEED = 3301


def reader(folder, arm, seed):
    p = folder / f"{arm}-{seed}"
    meta = json.loads((p / "setup.json").read_text())
    done = json.loads((p / "complete.json").read_text())
    options = meta["options"]
    length = options["slots"]
    assert length % 128 == 0 and options["version"] == 2
    assert meta["settings"]["seed"] == seed and meta["order"] == schedule(arm, length, seed)
    assert meta["initial"] == sha(p / "0.pt") and done["final"] == sha(p / f"{length}.pt")
    assert sum(done["decisions"].values()) == SLOT * length
    for file, value in meta["source"].items():
        assert sha(HOME / file) == value
    return p, length


def outputs(weights, obs):
    value = torch.from_numpy(obs)[None]
    for i in (0, 2, 4):
        value = torch.nn.functional.linear(value, weights[i], weights[i + 1])
        if i < 4:
            value = value.tanh()
    return value[0].clamp(-1, 1).numpy()


def params(source, name):
    loaded = torch.load(source, weights_only=True, map_location="cpu")
    weights = [loaded[k] for k in KEYS]
    for w, shape in zip(weights, SHAPES, strict=True):
        if w.dtype != torch.float32 or tuple(w.shape) != shape or not torch.isfinite(w).all():
            raise ValueError(f"Unexpected architecture for {name}")
    return {name + "/" + k: v.numpy().copy() for k, v in zip(KEYS, weights, strict=True)}


def fingerprint(weights):
    return hashlib.sha256(b"".join(a.tobytes() for a in weights)).hexdigest()


def validate_file(file, entries, sources=None):
    rng = np.random.default_rng(330173)
    vectors = rng.normal(size=(5, 64)).astype(np.float32)
    vectors[0] = 0.0
    expected = set()
    with np.load(file, allow_pickle=False) as z:
        for row in entries:
            prefix = row["section"] + "/"
            expected.update(prefix + k for k in KEYS)
            arrays = [z[prefix + k] for k in KEYS]
            for a, shape in zip(arrays, SHAPES, strict=True):
                assert a.shape == shape and a.dtype == np.float32 and np.isfinite(a).all()
            assert fingerprint(arrays) == row["mean_sha256"]
            weights = [torch.from_numpy(a) for a in arrays]
            if sources is not None:
                original = actor(sources[row["section"]])
            for x in vectors:
                commands = outputs(weights, x)
                assert commands.shape == (6,) and np.max(abs(commands)) <= 1
                if sources is not None:
                    np.testing.assert_array_equal(original(x), commands)
        assert len(expected) == len(z.files) and set(z.files) == expected


def library(target, group, seeds, arms, units=None, all_marks=False, omit_public=False):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", group):
        raise ValueError("Choose an existing local training group")
    if not seeds or not arms or len(set(seeds)) != len(seeds) or len(set(arms)) != len(arms):
        raise ValueError("Choose distinct seeds and schedules")
    if units is not None and (len(set(units)) != len(units) or not units):
        raise ValueError("Choose distinct units")
    target.mkdir(parents=True, exist_ok=False)
    data = {"version": "arena-1", "group": group, "entries": []}
    for seed in seeds:
        arrays, rows, sources = {}, [], {}
        name = f"means-{seed}.npz"
        for arm in arms:
            folder, length = reader(OUT / group, arm, seed)
            marks = snapshots(arm) if all_marks else (units or WEEKS)
            if set(marks) - set(snapshots(arm)):
                raise ValueError(f"Requested unit unavailable for {arm}")
            for u in sorted(marks, reverse=True):
                if omit_public and seed == PUBLIC_SEED and u in WEEKS:
                    continue
                section = f"{arm}-{seed}-u{u:03}"
                slot = u * length // 128
                path = folder / f"{slot}.pt"
                sources[section] = path
                own = params(path, section)
                arrays.update(own)
                tag = f"{NAMES[arm]} {seed}"
                rows.append(
                    dict(
                        name=f"{tag} u{u:03}",
                        group=tag,
                        age=f"Unit {u} of 128",
                        like="academy",
                        file=name,
                        section=section,
                        arm=arm,
                        seed=seed,
                        unit=u,
                        slot=slot,
                        decisions=slot * SLOT,
                        source_sha256=sha(path),
                        mean_sha256=fingerprint(own.values()),
                    )
                )
        if rows:
            file = target / name
            with file.open("xb") as f:
                np.savez_compressed(f, **arrays)
            validate_file(file, rows, sources)
            h = sha(file)
            for row in rows:
                row["sha256"] = h
            data["entries"].extend(rows)
            print(
                seed,
                len(rows),
                "entries",
                len({r["mean_sha256"] for r in rows}),
                "distinct means",
                flush=True,
            )
    if not data["entries"]:
        raise ValueError("Empty catalog")
    with (target / "manifest.json").open("x") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def verify(folder):
    data = json.loads((folder / "manifest.json").read_text())
    assert data["version"] == "arena-1" and data["entries"]
    entries = data["entries"]
    assert len({r["name"] for r in entries}) == len(entries)
    for name in sorted({r["file"] for r in entries}):
        assert re.fullmatch(r"means-\d+\.npz", name)
        rows = [r for r in entries if r["file"] == name]
        assert {r["sha256"] for r in rows} == {sha(folder / name)}
        validate_file(folder / name, rows)
    print("Checked", len(entries), "controllers in", len({r["file"] for r in entries}), "archives")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", type=Path)
    p.add_argument("--group", default="confirm")
    p.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    p.add_argument("--seeds", type=int, nargs="+", default=[PUBLIC_SEED])
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--units", type=int, nargs="+")
    mode.add_argument("--all-marks", action="store_true")
    mode.add_argument("--verify", action="store_true")
    p.add_argument("--omit-public", action="store_true", help="exclude the nine classroom ages of 3301")
    a = p.parse_args()
    torch.set_num_threads(1)
    if not a.verify:
        library(a.target, a.group, a.seeds, a.arms, a.units, a.all_marks, a.omit_public)
    verify(a.target)
