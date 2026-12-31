"""Publish new sealed rungs and closed evidence without changing a race in progress."""

import argparse
import time
import traceback

from . import evidence, inventory
from . import store as s


def signature():
    return [
        [str(p.name), p.stat().st_mtime_ns]
        for root in [s.II, s.III]
        for p in [
            root / "confirmation-lock.json",
            root / "complete.json",
            *sorted((root / "rungs").glob("*.json")),
        ]
        if p.exists()
    ] + [["scale", (s.LOCAL / "scale").exists()]]


def update():
    # Keep the initial HPO cohort fixed, even as new PPO jobs are admitted.
    if (s.LOCAL / "actors.json").exists():
        items = s.read(s.LOCAL / "actors.json")
        if "original-Atlas-0" not in items:
            for i, r in inventory.extra_histories():
                items[i] = (r, inventory.public(i, r))
        for i, r, m in inventory.critics():
            items[i] = (r, dict(inventory.public(i, r), **m))
    else:
        items = inventory.load()
    inventory.publish(items, (s.LOCAL / "scale").exists())
    evidence.refresh(items)
    return len(items)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    while True:
        mark = signature()
        stamp = s.LOCAL / "refreshed.json"
        if not stamp.exists() or mark != s.read(stamp) or not args.watch:
            try:
                print("Published", update(), "catalog entries")
                s.atomic(stamp, s.dump(mark).encode())
            except Exception:
                if not args.watch:
                    raise
                traceback.print_exc()
        if not args.watch:
            break
        time.sleep(90)
