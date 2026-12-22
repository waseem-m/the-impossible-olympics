"""Compare the live Arena's observations and actions with the original Academy controller."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

# This file may run under the separate live worktree before the PRs are merged.
# The live checkout supplies the simulator and its own registry. The Academy
# source supplies the observation reference and the chosen, explicit export.
if __name__ == "__main__" and not __package__:
    here = Path(__file__).resolve().parent
    # Running this file directly would shadow live/pilots.py with academy/pilots.py.
    sys.path[:] = [p for p in sys.path if Path(p).resolve() != here]
    sys.path.append(str(here.parent))

from actors import actor
from academy.environment import OUT, Lesson
from academy.train import sha
from academy.export import verify
from arena_runtime.registry import Registry, ACADEMY
from arena_runtime.race import Race, rerun
from arena_runtime.settings import Ticket, Physics


def check(library, original=True, frames=10):
    verify(library)
    book = Registry(None if library.resolve() == ACADEMY.resolve() else library)
    data = json.loads((library / "manifest.json").read_text())
    counts = Counter()
    for row in data["entries"]:
        title = row["name"]
        entry = book[title]
        assert entry.body == "walk" and entry.mode == "academy" and entry.section == row["section"]
        if original:
            path = OUT / data["group"] / f"{row['arm']}-{row['seed']}" / f"{row['slot']}.pt"
            assert sha(path) == row["source_sha256"]
            predict = actor(path)
        t = Ticket(event="hurdles", names=(title,), key=45330110, level="varied")
        r = Race(t, book)
        (lane,) = r.lanes
        for _ in range(frames):
            if r.done:
                break
            # Check the current command before any integration, including clocks,
            # height/range bin boundaries and multiple values of forward speed.
            e = lane.e
            ref = SimpleNamespace(
                data=e.data,
                t=e.t,
                limit=e.limit,
                x=e.x,
                static=False,
                reading=None,
                bars=e.bars,
                next=e.next,
            )
            genuine = Lesson.obs(ref)
            np.testing.assert_array_equal(lane.obs, genuine)
            expected = lane.policy(genuine.copy())
            if original:
                np.testing.assert_array_equal(expected, predict(genuine))
            counts["live_ticks"] += 1
            r.next_frame()
        for gap in (-2.0, -1.800001, -1.799999, -0.04, 0.0, 0.15, 1.24, 3.599999, 3.6, 4.2):
            # Sensor-only tests on native qpos and qvel. This disposable lane is
            # never scored, and no changed coordinate is integrated or filmed.
            e = lane.e
            saved = e.next, e.bars
            try:
                e.next = 0
                e.bars = ((e.x + gap, 0.31),)
                ref = SimpleNamespace(
                    data=e.data,
                    t=e.t,
                    limit=e.limit,
                    x=e.x,
                    static=False,
                    reading=None,
                    bars=e.bars,
                    next=0,
                )
                expected = Lesson.obs(ref)
                np.testing.assert_array_equal(e.obs(), expected)
                if original:
                    np.testing.assert_array_equal(lane.policy(expected), predict(expected))
                counts["boundary_checks"] += 1
            finally:
                e.next, e.bars = saved
        counts["entries"] += 1
    names = tuple(r["name"] for r in data["entries"] if r["unit"] == 128)[:3]
    if not names:
        names = (data["entries"][0]["name"],)
    mixed = Race(Ticket("hurdles", names, 45330110, level="varied"), book)
    mixed.advance(200)
    if not mixed.done:
        mixed.intervene(Physics(gravity=70, grip=74))
        mixed.advance(1000)
        if not mixed.done:
            mixed.intervene()
    receipt = mixed.finish()
    assert rerun(receipt, book).receipt() == receipt
    return dict(
        library=sha(library / "manifest.json"),
        original=original,
        **counts,
        live_roster=len(book.names),
        exhibition=receipt,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--deployed-only", action="store_true")
    p.add_argument("--ticks", type=int, default=10)
    a = p.parse_args()
    torch.set_num_threads(1)
    doc = check(a.folder, not a.deployed_only, a.ticks)
    if a.out:
        with a.out.open("x") as f:
            json.dump(doc, f, indent=2)
            f.write("\n")
    print({k: v for k, v in doc.items() if k != "exhibition"})
    print("Exact re-integration of", doc["exhibition"]["ticket"]["names"])


if __name__ == "__main__":
    main()
