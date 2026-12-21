"""Descriptive training diagnostics at the 16 regular eight-unit intervals."""

import argparse
import csv
import json
from math import isclose, isfinite
from pathlib import Path

import torch

from academy.examine import ARMS, CURVE, SEEDS
from academy.train import OUT, BATCH, SLOT, sha

UNITS = 8
STEPS = UNITS * 3 * SLOT
UPDATES = STEPS // BATCH
EPOCHS = 7
MOTORS = ("thigh", "leg", "foot", "thigh_left", "leg_left", "foot_left")
MOTOR_DRAWS = STEPS * len(MOTORS)
RATIO_CHECKS = STEPS * EPOCHS


def count(fraction, n):
    """Restore the integer numerator. Reject a mismatched denominator."""
    exact = float(fraction) * n
    if not 0 <= exact <= n or abs(round(exact) - exact) > 1e-6:
        raise ValueError((fraction, n))
    return round(exact)


def spread(folder, unit):
    saved = torch.load(folder / f"{unit * 3}.pt", map_location="cpu", weights_only=True)
    s = saved["log_std"].exp()
    assert s.shape == (6,) and torch.isfinite(s).all() and s.min() > 0
    return s


def windows(folder, arm, seed):
    meta = json.loads((folder / "setup.json").read_text())
    cfg = meta["settings"]
    assert cfg["n_epochs"] == EPOCHS and cfg["batch_size"] == 256 and cfg["clip_range"] == 0.2
    assert cfg["seed"] == seed and cfg["ent_coef"] == 0 and not cfg["use_sde"]
    assert meta["options"]["slots"] == 384 and meta["options"]["lr"] == 0.00022
    assert (spread(folder, 0) == 0.5).all()
    with (folder / "progress.csv").open() as f:
        rows = csv.DictReader(f)
        for unit in CURVE[1:]:
            motor, ratio = 0, 0
            for i in range((unit // UNITS - 1) * UPDATES, unit // UNITS * UPDATES):
                r = next(rows)
                assert int(r["update"]) == i + 1 and int(r["steps"]) == (i + 1) * BATCH
                assert r["skill"] == meta["order"][i * BATCH // SLOT]
                motor += count(r["saturation"], BATCH * 6)
                ratio += count(r["clip_fraction"], BATCH * EPOCHS)
            # The logger reports the new policy after its final gradient step.
            # The two counts above describe the preceding period of practice.
            sigma = spread(folder, unit)
            assert sigma.mean().item() == float(r["std"])
            yield dict(
                arm=arm,
                seed=seed,
                unit=unit,
                motor_over=motor,
                ratio_outside=ratio,
                **dict(zip(MOTORS, sigma.tolist(), strict=True)),
            )
        assert next(rows, None) is None


def read(file, ledger, seeds=SEEDS):
    """Check all intervals against independent, whole-run statistics."""
    with file.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(ARMS) * len(seeds) * 16
    result = {}
    for arm in ARMS:
        result[arm] = []
        for seed in seeds:
            series = {"spread": [0.5], "motor": [None], "ratio": [None]}
            block = [r for r in rows if r["arm"] == arm and int(r["seed"]) == seed]
            assert [int(r["unit"]) for r in block] == list(CURVE[1:])
            for row in block:
                sigma = [float(row[k]) for k in MOTORS]
                assert all(isfinite(v) and v > 0 for v in sigma)
                series["spread"].append(sum(sigma) / len(sigma))
                for key, name, denominator in (
                    ("motor", "motor_over", MOTOR_DRAWS),
                    ("ratio", "ratio_outside", RATIO_CHECKS),
                ):
                    number = int(row[name])
                    assert 0 <= number <= denominator
                    series[key].append(number / denominator)
            ref = ledger[arm, seed]
            for name, v in (
                ("last_std", series["spread"][-1]),
                ("saturation", sum(series["motor"][1:]) / 16),
                ("clip", sum(series["ratio"][1:]) / 16),
            ):
                assert isclose(v, float(ref[name]), rel_tol=0, abs_tol=6e-7), (arm, seed, name)
            result[arm].append(series)
    return result


def export(dest, ledger, seeds=SEEDS):
    outputs = []
    for seed in seeds:
        for a in ARMS:
            folder = OUT / "confirm" / f"{a}-{seed}"
            assert (folder / "complete.json").is_file()
            assert sha(folder / "384.pt") == ledger[a, seed]["final"]
            outputs.extend(windows(folder, a, seed))
    with dest.open("x") as f:
        writer = csv.DictWriter(f, fieldnames=list(outputs[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(outputs)
    read(dest, ledger, seeds)
    print(len(outputs), "intervals checked against the training ledger.", sha(dest))


def index(path):
    with path.open() as f:
        return {(r["arm"], int(r["seed"])): r for r in csv.DictReader(f)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Folder containing confirm-ledger.csv")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    path = args.folder / "exploration.csv"
    ledger = index(args.folder / "confirm-ledger.csv")
    if args.verify:
        read(path, ledger)
        print("Verified all intervals against whole-run totals.", sha(path))
    else:
        export(path, ledger)
