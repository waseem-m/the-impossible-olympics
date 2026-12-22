"""Time both 24 m classes in the real Arena loop, then verify every receipt."""

import argparse
from itertools import pairwise
import json
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import cv2 as cv
import torch

from arena_runtime.pace import Observer
from arena_runtime.player import Screen, loop
from academy.live_match import Final, Card, catalog, verify
from academy.match_art import Field


def run(screen, ui, folder, card):
    d = Final(ui.registry, folder, card)
    d.start()
    d.tick(3.0)
    observer = Observer(screen, d)
    observer.show(ui.draw(d))
    observer.frames.clear()
    start = time.monotonic()
    loop(d, ui, observer)
    elapsed = observer.end - start
    spec, heat = verify(d.saved, ui.registry)
    assert spec == card
    frames = [0] + [ms for _, ms in observer.frames if ms > 0]
    assert frames[-1] == heat.ms and all(a < b for a, b in pairwise(frames))
    return dict(
        driver=screen.driver,
        mode=card.title,
        key=card.key,
        verified=True,
        frames=len(frames) - 1,
        possible=ceil(heat.ms / 20),
        simulation=heat.ms / 1000,
        wall=round(elapsed, 4),
        max_spacing_ms=max(b - a for a, b in pairwise(frames)),
        decisions=sum(l.body.t for l in heat.lanes),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    ui = Field(catalog())
    ui.warm()
    screen = Screen()
    try:
        with TemporaryDirectory() as directory, args.output.open("x") as f:
            for card in (Card(), Card(twin="Academy")):
                row = run(screen, ui, Path(directory), card)
                print(json.dumps(row), file=f, flush=True)
                print(row, flush=True)
    finally:
        screen.close()


if __name__ == "__main__":
    main()
