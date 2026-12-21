"""Render the 12-page Academy report directly from the reviewed evidence."""

import argparse
from io import BytesIO
import json
from pathlib import Path
import subprocess

from reportlab.lib.utils import ImageReader
from academy.report_art import (
    Sheet,
    BASE,
    WIDTH,
    HEIGHT,
    L,
    R,
    WIDTH_IN,
    NIGHT,
    INK,
    WHITE,
    TEAL,
    WARM,
    VIOLET,
    SUB,
    BLUE,
    RULE,
    CLOUD,
)
from academy.report_data import Data
from academy.report_lessons import dose, clock
from academy.report_methods import methods, scope
from academy.report_results import primary, racing, retention, commands, transfer, robustness
from academy.train import sha


def genuine_frame():
    folder = BASE / "films"
    movie = folder / "Graduation_Day.mp4"
    master = json.loads(movie.with_suffix(".json").read_text())
    stamp = json.loads((folder / "Graduation_Day-copy.json").read_text())
    assert sha(movie) == stamp["copy_sha256"] and stamp["master_sha256"] == master["sha256"]
    assert [v["seed"] for v in master["data"]["tapes"]] == [3301] * 3
    assert [v["key"] for v in master["data"]["tapes"]] == [333001] * 3
    # Fixed close-up, 109 frames into the first-obstacle replay. Every lane
    # is aligned to its own crossing or nearest approach, as in the film.
    start = next(b for b in master["beats"] if b[1] == "intro" and b[0] > 0)
    assert start[1] == "intro"
    frame = start[0] + 109
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "1",
            "-i",
            str(movie),
            "-an",
            "-vf",
            f"select=eq(n\\,{frame})",
            "-frames:v",
            "1",
            "-c:v",
            "png",
            "-threads",
            "1",
            "-f",
            "image2pipe",
            "-",
        ]
    )
    image = ImageReader(BytesIO(raw))
    assert image.getSize() == (1280, 720)
    return image


def cover(s, notes):
    s.page = 1
    s.c.bookmarkPage("p1")
    s.c.addOutlineEntry("The Olympic Academy", "p1")
    s.box(0, 0, WIDTH, 429, NIGHT)
    s.logo(L, 26, 18)
    s.word(L + 41, 40, "THE IMPOSSIBLE OLYMPICS", 10.1, WHITE, "blk")
    s.word(R, 40, "DEVELOPMENT STUDY     /     DECEMBER 2026", 9.3, CLOUD, "blk", "r")
    s.word(L, 99, "The Olympic Academy", 45, WHITE, "race", limit=WIDTH_IN)
    s.word(L, 134, "Should a hurdler learn one skill at a time?", 20.6, BLUE, "blk", limit=WIDTH_IN)
    h = WIDTH_IN * 9 / 16
    s.c.drawImage(genuine_frame(), L, HEIGHT - 161 - h, WIDTH_IN, h)
    s.lines(
        L,
        468,
        WIDTH_IN,
        "The first hurdle in Graduation Day. Each close-up follows the same reset in its own lane, "
        "aligned to the crossing or closest approach. Training seed 3301, demonstration start 333001.",
        9.8,
        13.2,
        count=2,
    )
    s.heading(517, "What we found", "Seven coaches   /   Sixteen training seeds   /   One body")
    for i, (metric, title, comment) in enumerate(notes["cover"]):
        y = 539 + i * 82
        s.rule(L, y, R, y, RULE)
        s.word(L, y + 33, metric, 21.4, (TEAL, VIOLET, WARM)[i], "race", limit=110)
        s.word(L + 123, y + 23, title, 12.6, INK, "blk", limit=WIDTH_IN - 123)
        s.lines(L + 123, y + 41, WIDTH_IN - 123, comment, 10.7, 14, SUB, count=3)
    s.end("Research supplement   /   Development evidence only")


def publish(target):
    data = Data()
    notes = json.loads((BASE / "reading.json").read_text())
    assert notes["evidence"] == sha(BASE / "evidence/confirm.npz")
    assert len(notes["cover"]) == 3
    temp = BytesIO()
    s = Sheet(temp)
    cover(s, notes)
    methods(s)
    for draw in (primary, racing, dose, retention, commands, transfer, robustness, clock):
        draw(s, data, notes)
    scope(s)
    assert s.c.getPageNumber() == 13
    s.c.save()
    target.parent.mkdir(exist_ok=True, parents=True)
    with target.open("xb") as f:
        f.write(temp.getvalue())
    print("12 pages,", s.labels, "text lines,", target.stat().st_size, "bytes", sha(target))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    opts = parser.parse_args()
    publish(opts.target)
