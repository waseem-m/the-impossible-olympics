"""Optional offline numerical check, independent of training and scoring.

Send the same fixed observation matrix to every exported actor. Time one and
two explicit CUDA streams after warm-up. No GPU output enters a simulator.
"""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from academy.environment import EXAMS, HOME, Lesson
from academy.export import KEYS, outputs, verify
from academy.projection import digest
from academy.train import sha

WIDTH = 2048
CHUNK = 8
ATOL = 5e-5
AGES = (4, 12, 28, 36, 52, 64, 128)
REPEATS = 6


def collect(folders):
    rows, names, arrays = [], set(), []
    for folder in folders:
        verify(folder)
        manifest = json.loads((folder / "manifest.json").read_bytes())
        assert manifest["group"] == "confirm"
        for file in sorted({r["file"] for r in manifest["entries"]}):
            with np.load(folder / file, allow_pickle=False) as z:
                for row in manifest["entries"]:
                    if row["file"] != file:
                        continue
                    if row["section"] in names:
                        raise ValueError("Provide disjoint actor libraries")
                    names.add(row["section"])
                    arrays.append([torch.from_numpy(z[row["section"] + "/" + k]) for k in KEYS])
                    rows.append(row)
    return rows, [torch.stack(parts) for parts in zip(*arrays, strict=True)]


def observations(rows, layers):
    """Seven real development lessons, one fixed reset, no interpolated state."""
    obs, moves, source, specs = [], [], [], []
    lane = Lesson(version=2)
    for lesson, unit in zip(EXAMS, AGES, strict=True):
        i = next(
            j
            for j, r in enumerate(rows)
            if (r["arm"], r["seed"], r["unit"]) == ("academy", 3301, unit)
        )
        policy = [layer[i] for layer in layers]
        x = lane.begin(lesson, 333001)
        start = len(obs)
        while not lane.stop:
            u = outputs(policy, x)
            obs.append(x)
            moves.append(u)
            source.append(i)
            x, *_ = lane.step(u)
        specs.append(dict(lesson=lesson, unit=unit, decisions=len(obs) - start))
    assert len(obs) >= WIDTH
    idx = np.linspace(0, len(obs) - 1, WIDTH, dtype=int)
    assert len(set(idx)) == WIDTH
    return (
        torch.from_numpy(np.stack(obs)[idx]),
        torch.from_numpy(np.stack(moves)[idx]),
        torch.tensor(source)[idx],
        specs,
    )


def cpu_policy(layers, x, out):
    """Independent reference, one matrix per actor and ordinary Torch linear layers."""
    for j, params in enumerate(zip(*layers, strict=True)):
        a = x
        for i in (0, 2, 4):
            a = torch.nn.functional.linear(a, params[i], params[i + 1])
            if i < 4:
                a.tanh_()
        out[j].copy_(a.clamp_(-1, 1))


def group_policy(layers, x):
    """Independent actors in the first dimension. No reduction across actors."""
    value = x.expand(len(layers[0]), -1, -1)
    for k in (0, 2, 4):
        value = torch.baddbmm(layers[k + 1][:, None, :], value, layers[k].transpose(1, 2))
        if k < 4:
            value.tanh_()
    return value.clamp_(-1, 1)


def compare(expected, actual):
    assert expected.shape == actual.shape
    worst, count = 0.0, 0
    for left, right in zip(expected.split(64), actual.split(64), strict=True):
        d = (left - right).abs()
        assert torch.isfinite(d).all()
        count += int((d > ATOL).sum())
        worst = max(worst, float(d.max()))
    return {"max_abs": worst, "above_tolerance": count}


def host(layers, x, reference):
    """Same chunks with the CPU backend. The reference uses one actor at a time."""
    times = []
    result = torch.empty_like(reference)
    for r in range(REPEATS + 1):
        t0 = perf_counter()
        for lo in range(0, len(reference), CHUNK):
            group = slice(lo, lo + CHUNK)
            result[group].copy_(group_policy([p[group] for p in layers], x))
        elapsed = perf_counter() - t0
        if r:
            times.append(round(elapsed * 1000, 4))
        stats = compare(reference, result)
        assert not stats["above_tolerance"]
    return dict(**stats, median_ms=round(median(times), 4), times_ms=times)


def streams(layers, x, reference):
    # One GPU context. Shared inputs and weights remain resident. Every
    # independent chunk writes its own slice of a single pinned host buffer.
    torch.set_float32_matmul_precision("highest")
    params, states = [layer.cuda() for layer in layers], x.cuda()
    result = torch.empty_like(reference, pin_memory=True)
    streams = [torch.cuda.Stream() for _ in range(2)]
    torch.cuda.synchronize()
    times = {1: [], 2: []}
    checks = {}
    for r in range(REPEATS + 1):
        for n in (1, 2) if r % 2 == 0 else (2, 1):
            t0 = perf_counter()
            for j, lo in enumerate(range(0, len(reference), CHUNK)):
                group = slice(lo, lo + CHUNK)
                with torch.cuda.stream(streams[j % n]):
                    y = group_policy([p[group] for p in params], states)
                    result[group].copy_(y, non_blocking=True)
            torch.cuda.synchronize()
            elapsed = perf_counter() - t0
            stats = compare(reference, result)
            if stats["above_tolerance"]:
                raise ArithmeticError(f"Difference exceeds tolerance on {n} streams")
            if r:
                times[n].append(round(elapsed * 1000, 4))
                stats["max_abs"] = max(stats["max_abs"], checks[n]["max_abs"])
            checks[n] = stats
    for n in times:
        checks[n].update(median_ms=round(median(times[n]), 4), times_ms=times[n])
    return dict(
        model=torch.cuda.get_device_name(0),
        rows=checks,
        peak_bytes=torch.cuda.max_memory_allocated(),
        chunk=CHUNK,
    )


@torch.inference_mode()
def check(folders, cuda=False):
    torch.set_num_threads(1)
    rows, layers = collect(folders)
    x, moves, owner, examples = observations(rows, layers)
    ref = torch.empty((len(rows), len(x), 6), dtype=torch.float32)
    cpu_policy(layers, x, ref)
    measured = compare(moves, ref[owner, torch.arange(len(x))])
    assert not measured["above_tolerance"]
    control = host(layers, x, ref)
    print("CPU reference passed for", len(rows), "policies", flush=True)
    doc = dict(
        manifest=[sha(f / "manifest.json") for f in folders],
        torch=torch.__version__,
        key=333001,
        examples=examples,
        inputs=digest(x.numpy()),
        observations=len(x),
        original=measured,
        cpu_group=control,
        actors=len(rows),
        unique_means=len({r["mean_sha256"] for r in rows}),
        scalars=ref.numel(),
        tolerance=ATOL,
        cuda_requested=cuda,
        cuda=None,
    )
    if cuda:
        try:
            if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 1024**3:
                doc["cuda"] = streams(layers, x, ref)
            else:
                doc["fallback"] = "CUDA unavailable or less than 1 GiB free"
        except (RuntimeError, ArithmeticError) as exc:
            doc["fallback"] = type(exc).__name__
            print("CUDA error. Kept CPU check.", exc, flush=True)
    return doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--extra", type=Path, default=HOME / "graduates")
    parser.add_argument("--cuda", action="store_true", help="Enable bounded optional GPU comparison")
    a = parser.parse_args()
    if a.dest.exists():
        parser.error("Choose a new output file")
    report = check([HOME / "athletes", a.extra], a.cuda)
    with a.dest.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(report, flush=True)
