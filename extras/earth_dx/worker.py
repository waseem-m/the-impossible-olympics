"""One independent PPO training process. Resume only from verified committed windows."""
import argparse
import fcntl
from pathlib import Path

from archive_store import artifacts, capacity
from tier1.common import EXTRAS, HOME, read, save, sha, stamp
from earth_dx.experiment import (advance, block, FIRST, EXTRA, BLOCK, ROUNDS, DECISIONS,
                                 MEASURE, reference, score, verify, origin)

LOG = EXTRAS / "logs/earth-dx-v1"


def run(seed, archive, until):
    root = artifacts("earth-dx-v1", expected=1 << 29)
    # Runner.persist checks available space on this worktree's dedicated archive mount.
    artifacts("tier1-v1").mkdir(exist_ok=True)
    folder = root / str(seed)
    if seed in FIRST:
        ref, control = reference(archive, seed)
    if (folder / "origin.json").exists():
        assert read(folder / "origin.json") == origin(seed)
    for i in range(BLOCK, until + 1, BLOCK):
        path = block(folder, i)
        if not (path / "complete.json").exists():
            capacity(HOME)
            if any(folder.glob("block-*/complete.json")):
                assert max(int(p.parent.name.split("-")[1])
                           for p in folder.glob("block-*/complete.json")) == i-BLOCK
            init = advance(folder, seed, i-BLOCK, i)
            if seed in FIRST:
                assert init == control["init"]
        record = verify(folder, i)
        if i in MEASURE:
            races = score(path/"policy.pt", path/"earth.json", seed, i, "dx")
            if seed in FIRST and i != BLOCK:
                baseline = score(block(ref, i)/"policy.pt", path/"t1.json", seed, i, "T1")
                assert [r["start"] for r in races] == [r["start"] for r in baseline]
            print(stamp(), seed, i, "upright", sum(r["survive"] for r in races),
                  "mean metres", sum(r["metres"] for r in races)/len(races), flush=True)
        print(stamp(), seed, i*DECISIONS, "committed", record["totals"]["elapsed_s"], flush=True)
    if until == ROUNDS and not (folder/"done.json").exists():
        if seed in FIRST:
            assert record["totals"]["poses"] == control["totals"]["poses"]
        save(folder/"done.json", dict(seed=seed, samples=ROUNDS*DECISIONS, finished=stamp(),
                                      origin=sha(folder/"origin.json"), final=record))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=FIRST+EXTRA)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--until", type=int, default=ROUNDS, choices=range(BLOCK, ROUNDS+1, BLOCK))
    args = parser.parse_args()
    LOG.mkdir(exist_ok=True, parents=True)
    with (LOG/f"{args.seed}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.seed, args.archive, args.until)
