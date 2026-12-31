"""Train a Cat from scratch using the original 12.8-second comparison study.

The default is a two-round pipeline check on development starts. Only --full
repeats the published budget and scores on the original comparison starts.
"""
import argparse
import csv
from pathlib import Path
from statistics import fmean, stdev
from tempfile import TemporaryDirectory

import numpy as np

import arena
import batch
import learning
import protocol
from check_results import TABLES, read_rows
from train import action


# Frozen after the separate development search in finals/design/COMPARISON_CHOICE.md.
# The last four rows isolate one change to PPO, as in finals/components.py.
# Each tuple names the optimizer path, learning rate, clip width and ablation.
RECIPES = {
    "ppo": ("PPO", 0.0003, 0.1, None),
    "reinforce": ("MC", 0.003, None, None),
    "baseline": ("Baseline", 0.003, None, None),
    "actor-critic": ("TD", 0.0003, None, None),
    "ppo-td": ("PPO", 0.0003, 0.1, "td"),
    "ppo-returns": ("PPO", 0.0003, 0.1, "returns"),
    "ppo-one-pass": ("PPO", 0.0003, 0.1, "one_pass"),
    "ppo-wide-clip": ("PPO", 0.0003, 0.2, "wide"),
}


def displacement(env, policy, start, tape):
    """Measure signed progress. The schedule fixes the physics for each command."""
    obs, _ = env.reset(seed=start, options={"tape": tape})
    for _ in range(arena.H):
        # Deployment uses the clipped Gaussian mean, with exploration disabled.
        obs, _, terminated, _, _ = env.step(action(policy, obs))
    applied, _, metres = env.last
    if not terminated or not np.isfinite(metres) or not np.array_equal(applied, tape):
        raise RuntimeError("Incomplete race or mismatched physics")
    return float(metres)


def evaluate(policy, starts, destination):
    """Recompute the score in finals/batch.py with a readable per-race trace."""
    fixed, changing = [], []
    env = arena.Race()
    try:
        with destination.open("x", newline="") as stream:
            rows = csv.writer(stream)
            rows.writerow(["start", "switch_on", "switch_off", "track", "metres"])
            for start, onset, end in starts:
                for label, tape in protocol.courses(onset, end):
                    metres = displacement(env, policy, start, tape)
                    rows.writerow([start, onset, end, label, metres])
                    group = fixed if label[0] == label[1] else changing
                    group.append(metres)
    finally:
        env.close()

    # Four fixed tracks and six changing tracks. Each family gets half the weight.
    if (len(fixed), len(changing)) != (4 * len(starts), 6 * len(starts)):
        raise RuntimeError("Incomplete course set")
    return (fmean(fixed) + fmean(changing)) / 2


def published_score(algorithm, component, seed, rounds):
    """Look up the archived endpoint only after the fresh evaluation has finished."""
    if component:
        rows = read_rows(TABLES / "components_seed.csv")
        candidates = (r for r in rows if r["variant"] == component)
    else:
        rows = read_rows(TABLES / "algorithm_seed.csv")
        candidates = (r for r in rows if r["method"] == algorithm and int(r["round"]) == rounds)
    # Require exactly one reference. Keep numerical differences visible across platforms.
    reference, = (float(r["score"]) for r in candidates if int(r["seed"]) == seed)
    return reference


def train_one(output, method, seed, full):
    algorithm, rate, clip, component = RECIPES[method]
    rounds = protocol.BUDGET["compare"][0] if full else 2
    starts = protocol.starts("compare") if full else arena.starts()[:1]
    folder = output / f"{method}-{seed}"
    print(f"{method} | seed {seed} | {rounds} rounds | {rounds * learning.SIZE:,} decisions",
          flush=True)

    # Each round collects six fresh trajectories before updating either network.
    # The original trainer also checks actual physics exposure and finite returns.
    result = learning.run(folder, "Jolt", seed, algorithm, rate, clip, rounds,
                          component=component)
    if result["final"] == batch.read(folder / "config.json")["init"]:
        raise RuntimeError("Weights did not change")
    # Rebuild the model from disk and verify its state against the training receipt.
    policy = batch.instantiate(folder, rounds)
    score = evaluate(policy, starts, folder / "races.csv")
    print(f"  {len(starts) * 10} races | {score:.4f} m | {result['wall']:.1f} s training")
    if full:
        reference = published_score(algorithm, component, seed, rounds)
        print(f"  archived {reference:.4f} m | difference {score - reference:+.3g} m")
    return score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=RECIPES, default="ppo")
    parser.add_argument("--full", action="store_true",
                        help="512 rounds for each of five original training seeds")
    parser.add_argument("--seed", type=int, choices=protocol.SEEDS["compare"],
                        help="Run only this comparison seed")
    parser.add_argument("--out", type=Path, help="New absolute directory for outputs")
    args = parser.parse_args()
    if args.out and (not args.out.is_absolute() or args.out.exists()):
        parser.error("--out must be an unused absolute path")
    seeds = protocol.SEEDS["compare"]
    if args.seed is not None:
        seeds = [args.seed]
    elif not args.full:
        seeds = seeds[:1]

    if not args.full:
        print("Pipeline check only. Two rounds cannot establish performance.")
    with TemporaryDirectory(prefix="olympics-cat-") as temp:
        output = args.out or Path(temp)
        if args.out:
            output.mkdir(parents=True, exist_ok=False)
        scores = [train_one(output, args.method, seed, args.full) for seed in seeds]
        if len(scores) > 1:
            print(f"Across {len(scores)} seeds | {fmean(scores):.2f} ± {stdev(scores):.2f} m (SD)")
        if args.out:
            print(f"Saved models, metrics and race records in {output}")


if __name__ == "__main__":
    main()
