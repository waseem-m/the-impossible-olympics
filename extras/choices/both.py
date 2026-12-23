"""Frozen practice and independent physical records for the two-opponent follow-up."""
from argparse import ArgumentParser
from functools import lru_cache
from itertools import product
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic, process_time

import numpy as np
import torch

from choices import second as s, core as c, repeated, refine, outcomes
from rival import game, live_test, track, evaluate


ROOT = s.HERE / "evidence/both"
GROUPS = [refine.SEEDS[k:k + 4] for k in range(0, 12, 4)]
RUNNERS = ("leg", "all")
KEYS = range(387500, 387692)
TESTS = ("new", "memory3", "mixed")
PARENT = ("parent", "parent")
MODELS = (PARENT, *product(s.SIGNALS, TESTS))


def inputs():
    extra = (Path(__file__), s.HERE/"BOTH.md", s.DEST/"actors.npz", Path(repeated.__file__))
    return {**s.stamp(), **{p.name: c.sha(p) for p in extra}}


def identity(folder, release):
    # Bind field and independent runs to the frozen fits, before any examination.
    return dict(code=inputs(), frozen=c.sha(folder/"receipt.json"), release=release,
                keys=list(KEYS) if release else [], seeds=refine.SEEDS)


def manifest(dest, record):
    with (dest/"receipt.json").open("x") as f:
        json.dump(record, f, indent=2)
        f.write("\n")


def validate_group(arrays, group, parents):
    order = s.methods(group)
    for i, start in enumerate(s.inherited(order, parents)):
        v = arrays[f"p{i}"]
        assert v.shape == (len(s.MARKS), *start.shape)
        np.testing.assert_array_equal(v[0], start)
        assert np.isfinite(v).all()
    assert arrays["trace"].shape == (s.MARKS[-1], 5, len(order))
    assert np.isfinite(arrays["trace"]).all()
    if tuple(group) == s.PILOTS:
        with np.load(s.DEST/"actors.npz", allow_pickle=False) as pilot:
            for name, a in arrays.items():
                np.testing.assert_array_equal(a, pilot[name])
    return order


def fit(folder, device):
    start, cpu = monotonic(), process_time()
    hardware = c.hardware(device)
    train, _, parents, _ = s.data()
    folder.mkdir(parents=True, exist_ok=False)
    groups = []
    for group in GROUPS:
        order = s.methods(group)
        before = monotonic()
        weights, trace = s.optimize(s.inherited(order, parents), order, train, device, s.MARKS)
        cost = monotonic() - before
        data = {f"p{i}": np.stack(a) for i, a in enumerate(zip(*weights, strict=True))}
        data["trace"] = trace
        validate_group(data, group, parents)
        path = folder/f"{group[0]}.npz"
        with path.open("xb") as f:
            np.savez_compressed(f, **data)
        groups.append(dict(seeds=group, entries=order, seconds=cost, sha=c.sha(path)))
        print(group, len(order), round(cost, 3), flush=True)
    manifest(folder, dict(code=inputs(), groups=groups, device=hardware,
                          updates=s.MARKS[-1], marks=s.MARKS,
                          total_fits=sum(len(g["entries"]) for g in groups),
                          cpu=process_time()-cpu, wall=monotonic()-start))


@lru_cache(None)
def load(folder):
    info = outcomes.load(folder/"receipt.json")
    assert info["code"] == inputs() and info["marks"] == list(s.MARKS)
    assert info["updates"] == 256 and info["total_fits"] == 120
    _, _, parents, _ = s.data()
    weights = {PARENT: parents}
    records = {}
    for group, spec in zip(GROUPS, info["groups"], strict=True):
        path = folder/f"{group[0]}.npz"
        assert c.sha(path) == spec["sha"] and list(group) == spec["seeds"]
        with np.load(path, allow_pickle=False) as a:
            order = validate_group(a, group, parents)
            assert spec["entries"] == [list(t) for t in order]
            last = [torch.from_numpy(a[f"p{i}"][-1]) for i in range(6)]
        for j, (signal, label, seed) in enumerate(order):
            records[signal, label, seed] = [w[j] for w in last]
    for sig, label in product(s.SIGNALS, s.ALPHA):
        values = [records[sig, label, seed] for seed in refine.SEEDS]
        weights[sig, label] = [torch.stack(v) for v in zip(*values, strict=True)]
    return weights


def field(folder, dest, workers):
    load(folder)
    dest.mkdir(parents=True, exist_ok=True)
    token = identity(folder, True)
    for name in RUNNERS:
        if not (dest/f"{name}.npz").exists():
            repeated.generate(dest, name, KEYS, workers)
        grid(dest, name)
    manifest(dest, dict(**token, files={f"{n}.json": c.sha(dest/f"{n}.json") for n in RUNNERS}))


def grid(folder, runner):
    p = folder/f"{runner}.npz"
    proof = outcomes.load(p.with_suffix(".json"))
    assert proof["keys"] == list(KEYS) and proof["name"] == runner
    assert proof["source"] == c.sha(Path(repeated.__file__))
    assert proof["engine"] == repeated.access.REQUIRED and proof["digest"] == c.sha(p)
    assert proof["count"] == len(KEYS)*(1 + c.N)
    table = c.read(p, KEYS)
    with np.load(p, allow_pickle=False) as a:
        assert proof["actor"] == str(a["runner"]) == track.entrant(runner)["sha256"]
        assert proof["body"] == str(a["body"]) == c.sha(track.WALK_XML)
        assert int(a["result"][:, :, 2].sum()) == proof["total_steps"]
        return table, a["result"], a["proof"]


def menu():
    return product(RUNNERS, KEYS[:8], MODELS, refine.SEEDS)


def live_run(job):
    folder, runner, key, pair, seed = job
    started = process_time()
    values = load(folder)[pair]
    index = refine.SEEDS.index(seed)
    actor = {k: w[index].clone() for k, w in zip(refine.WEIGHTS, values, strict=True)}
    j, trace, metres, recovery = live_test.play(runner, key, "state", game.StopRule(actor))
    return dict(runner=runner, key=key, signal=pair[0], method=pair[1], seed=seed, index=j,
                trace=trace, metres=metres, recovery=recovery), process_time()-started


def live(folder, dest, workers):
    load(folder)
    dest.mkdir(parents=True, exist_ok=False)
    rows, cpu, start = [], 0., monotonic()
    with get_context("fork").Pool(workers) as pool:
        for row, cost in pool.imap(live_run, [(folder, *j) for j in menu()], chunksize=4):
            rows.append(row)
            cpu += cost
            if len(rows) % 96 == 0:
                print(len(rows), round(monotonic()-start, 2), flush=True)
    assert len(rows) == 1344
    evaluate.export(dest/"played.csv", rows)
    manifest(dest, dict(**identity(folder, True), cpu=cpu, wall=monotonic()-start, workers=workers,
                        rows=len(rows), sha=c.sha(dest/"played.csv")))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("operation", choices=("fit", "field", "live", "check"))
    p.add_argument("--fits", type=Path, default=ROOT/"fits")
    p.add_argument("--dest", type=Path)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    if a.operation != "check" and a.dest is None:
        p.error("provide a fresh --dest")
    if a.operation == "fit":
        fit(a.dest, a.device)
        load(a.dest)
    elif a.operation == "check":
        print(len(load(a.fits)), "rules per seed, pilot reproduced bit for bit")
    else:
        {"live": live, "field": field}[a.operation](a.fits, a.dest, a.workers)
