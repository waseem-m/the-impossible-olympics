"""Start independent transfer fits on fully trained cohorts, without early scoring."""

import argparse
import json
from multiprocessing import get_context
from types import SimpleNamespace

from academy.checks import validate
from academy.examine import ARMS, SEEDS
from academy.train import OUT, sha
from academy.transfer import arguments, course, fit

GROUP = "confirm"
DEST = "transfer"
SLOTS = 384
RATE = 0.00022


def plan(seeds):
    """Prepare exactly the same jobs as the main analysis for these whole blocks."""
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= set(SEEDS):
        raise ValueError("Use distinct primary block numbers")
    options = SimpleNamespace(
        seeds=tuple(seeds),
        group=GROUP,
        folder=DEST,
        slots=SLOTS,
        rate=RATE,
        tiny=False,
    )
    jobs = list(arguments(options))
    for _, folder, _, _, task, seed, coach, _ in jobs:
        target = course(folder, task, seed, coach)
        if target.exists():
            raise FileExistsError(target)
    return jobs


def check(seed):
    directory = OUT / GROUP
    paths = {a: directory / f"{a}-{seed}" for a in ARMS}
    for p in paths.values():
        if not (p / "complete.json").is_file():
            raise RuntimeError(f"Wait for the complete block, including {p.name}")
        settings = json.loads((p / "setup.json").read_text())["options"]
        assert settings["lr"] == RATE and settings["version"] == 2 and settings["slots"] == SLOTS
    records = [validate(directory, a, seed, SLOTS) for a in ARMS]
    assert len({r["initial"] for r in records}) == 1
    for age, partner in [(28, "no-up"), (3, "revisit")]:
        mark = f"{age * SLOTS // 128}.pt"
        assert sha(paths["academy"] / mark) == sha(paths[partner] / mark)


def run(seeds, workers):
    if workers < 1:
        raise ValueError("At least one worker is needed")
    jobs = plan(seeds)
    for seed in seeds:
        check(seed)
    with get_context("fork").Pool(min(len(jobs), workers)) as pool:
        for row in pool.imap_unordered(fit, jobs):
            print(*row, flush=True)
    print("Finished", len(jobs), "independent fits. Score all seeds with academy.transfer.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--workers", type=int, default=1)
    options = p.parse_args()
    run(options.seeds, options.workers)
