"""Reintegrate the three live classroom challenges and audit one repeated runner."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2 as cv
import numpy as np
import torch

HOME = Path(__file__).resolve().parent
if __name__ == "__main__" and not __package__:
    # Also supports a separate Live Arena worktree. Do not shadow live/pilots.py.
    sys.path[:] = [p for p in sys.path if Path(p).resolve() != HOME]

from arena_runtime.broadcast import finished, map_body, show_course, impact
from arena_runtime.challenges import heats
from arena_runtime.graphics import (
    colors,
    white,
    gold,
    COLD,
    RED,
    MINT,
    INK,
    navy,
    PANEL,
    fill,
    draw_body,
    pill,
    label,
    logo,
)
from arena_runtime.registry import Registry, ACADEMY
from arena_runtime.surface import scene, digits, ground
from arena_runtime.timeline import contacts, Timeline, pace
from arena_runtime.settings import Ticket
from track import BASES, TOP
from movies_extra import encode


NAME = "The_Lane_Swap"
LABELS = ("Three ages", "Race or prepare?", "Same lessons, new order")
SHORT = (
    ("Balance", "Flat running", "Graduation"),
    ("Direct", "Progressive", "Academy"),
    ("Academy", "Mixed", "Refreshers"),
)
QUESTIONS = (
    "One biped at three points in training. Who stays upright for 20 seconds?",
    "Add seven solid hurdles. Can the graduate from lane three still finish?",
    "New rivals. Same graduate in lane one. Can a different field change the run?",
)
# This is an illustration of three specified development tickets. The edit
# follows their verified outcomes. It cannot be re-used for other receipts.
LINES = (
    (
        (0, "Orange learned to stand. Cyan practised running. Purple finished all the lessons."),
        (3400, "The balancing student has a very literal interpretation of the assignment."),
        (6680, "Cyan fell. Watch the purple graduate and the metre marks on the track."),
        (11720, "Same starting pose. Different amounts and kinds of practice."),
        (16300, "Next up, the graduate takes on seven solid bars."),
    ),
    (
        (0, "Fast is fine. Every hurdle still needs flight, clearance and a stable landing."),
        (3500, "Keep an eye on purple at the second hurdle."),
    ),
    (
        (0, "Now the same Academy graduate wears orange."),
        (3440, "Same course, same starting pose. Watch the second hurdle again."),
    ),
)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Show:
    def __init__(self):
        lib = HOME / "athletes"
        registry = Registry(None if lib.resolve() == ACADEMY.resolve() else lib)
        self.movies = []
        self.records = []
        self.parts = []
        self.beats = []
        self.n = 0
        evidence = []
        for i, card in enumerate(heats(3301)):
            source = HOME / "tickets" / (card.name + ".json")
            receipt = source.parent / "receipts" / source.name
            doc = json.loads(receipt.read_bytes())
            assert Ticket(**json.loads(source.read_bytes())) == card.ticket == Ticket(**doc["ticket"])
            assert not doc["events"] and doc["quantum"] == 40 and doc["steps"] == 20
            film = Timeline.replay(doc, registry)
            self.movies.append(film)
            self.records.append(doc)
            assert all(a.dt == 2 for a in film.race.lanes)
            assert doc["end"] % 20 == 0
            self.add("question", i, 165, "intro")
            self.add("race", i, doc["end"] // 20, "go")
            self.add("stop", i, 120, "end" if doc["winners"] else 3)
            evidence.append(
                dict(
                    name=card.name,
                    ticket=sha(source),
                    receipt=sha(receipt),
                    finish_ms=film.race.ms,
                    trace=[r["trace"] for r in doc["lanes"]],
                )
            )
        # The same controller had no access to its opponents or lane number.
        a, b = self.movies[1].race.lanes[2], self.movies[2].race.lanes[0]
        x, y = self.records[1]["lanes"][2], self.records[2]["lanes"][0]
        assert self.movies[1].race.ticket.course() == self.movies[2].race.ticket.course()
        assert x == y and a.entry.title == b.entry.title == "Academy 3301 u128"
        assert np.stack(a.q).tobytes() == np.stack(b.q).tobytes()
        assert x["fall"] and x["bars"][1]["hit"] > 0
        # The judge stores a contact sample or solver interval index. An RK4
        # interval is observable only at its right edge. Wait for that edge.
        self.judged = x["bars"][1]["hit"] * a.dt
        assert a.e.contacts == b.e.contacts
        self.hit = (dict(a.e.contacts)[1] + 1) * a.dt
        self.stop = x["stop_ms"]
        print(
            "Judged interval label and first solver display", self.judged, self.hit, "ms", flush=True
        )
        assert self.judged == 5208 and self.stop == 6464 and self.stop == a.ms == b.ms
        assert 1 not in contacts(a, self.hit - 2) and 1 in contacts(a, self.hit)
        assert [d["winners"] for d in self.records] == [[3], [], []]
        assert all(lane["fall"] for doc in self.records[1:] for lane in doc["lanes"])
        assert [r["fall"] for r in self.records[0]["lanes"]] == [False, True, False]
        self.twins = (a, b)
        self.start = 4700
        assert (self.stop - self.start) % 4 == 0
        # Use one fixed magnification for the whole inset sequence. Measure
        # every displayed pose, including the helmet, before encoding.
        box = []
        for ms in range(3400, 20000, 20):
            for lane in self.movies[0].race.lanes:
                p = lane.shape(ms)
                height = float(p[:, :, 1].max()) + 0.24
                radius = float(abs(p[:, :, 0] - lane.position(ms)[0]).max()) + 0.24
                box.append((height, radius, ms))
        high, wide = max(x[0] for x in box), max(x[1] for x in box)
        self.scale = int(min(104, 196 / high, 126 / wide))
        self.highest = 165 + max(box)[2] // 20
        upper = max(
            float(a.shape(t)[:, :, 1].max()) + 0.24 for t in range(self.start, self.stop + 1, 4)
        )
        self.magnifier = int(min(124, 236 / upper))
        assert self.scale >= 60 and self.magnifier >= 90
        print(
            "Fitted detail views",
            self.scale,
            self.magnifier,
            "px/m across",
            len(box),
            "poses",
            flush=True,
        )
        self.add("double", None, (self.stop - self.start) // 4, "tick")
        self.add("audit", None, 224, "end")
        self.evidence = dict(
            scope="Live Arena development illustration. Three predeclared fields on start 45330110.",
            selection="All three Academy challenge tickets. Story and close-up chosen after viewing the receipts.",
            seed=3301,
            tickets=evidence,
            substep_ms=2,
            race_step_ms=20,
            matched_lane_numbers=[3, 1],
            equal_record=x,
            detail_pixels_per_metre=[self.scale, self.magnifier],
            equal_poses=len(a.q),
            bar_two_judge_label_ms=self.judged,
            bar_two_solver_report_ms=self.hit,
            closeup=[self.start, self.stop, 4],
            sequence=self.parts,
        )

    def add(self, kind, heat, length, sound):
        self.beats.append((self.n, sound))
        self.parts.append((self.n, self.n + length, kind, heat))
        self.n += length

    def frame(self, i):
        assert 0 <= i < self.n
        first, stop, kind, heat = next(p for p in self.parts if p[0] <= i < p[1])
        t = i - first
        if kind in ("double", "audit"):
            return self.double(self.start + 4 * t if kind == "double" else self.stop, kind == "audit")
        doc = self.records[heat]
        ms = 0 if kind == "question" else doc["end"] if kind == "stop" else t * 20
        view = self.movies[heat].view(ms)
        left, s = view.left, 1920 / view.span
        im = field(
            LABELS[heat].upper(),
            f"Q THEN {5 + heat}      •      HEAT {heat + 1} OF 3",
            ms,
            left,
            s,
            view.span,
        )
        course = self.movies[heat].race.ticket.course()
        for j, lane in enumerate(self.movies[heat].race.lanes):
            c, base = colors[j], BASES[j]
            hit = contacts(lane, ms)
            x = (lane.position(ms)[0] - left) * s
            if course:
                show_course(im, course, hit, left, base, s, x)
            if -s * 2 < x < 1920 + 2 * s:
                draw_body(im, "walk", *map_body(lane, ms, x, base, s), c, ms / 1000)
            if course:
                impact(im, lane, ms, base, left, s)
            fill(im, 13, base - 154, 266, 128, navy)
            fill(im, 13, base - 154, 7, 128, c)
            label(im, SHORT[heat][j], 35, base - 128, 29, c, face="BlackItalic", width=234)
            digits(im, f"{lane.position(ms)[0]:.2f} m", 35, base - 86, 32)
            over = finished(lane, ms)
            note = "Fell" if over else f"{len(hit)} hit" if hit else f"{pace(lane, ms):.1f} m/s"
            digits(im, note, 35, base - 48, 23, RED if over or hit else COLD)
        if kind == "question":
            pill(im, "THE LANE SWAP", 681, 164, 558, 67, gold, INK, 37)
            pill(im, QUESTIONS[heat], 94, 252, 1732, 89, navy, white, 37)
            msg = "Classroom challenge    /    Vote for orange, cyan, purple or no winner."
        elif kind == "race":
            msg = next(v for k, v in reversed(LINES[heat]) if k <= ms)
            if heat == 0 and ms >= 3400:
                self.detail(im, ms)
        elif heat == 0:
            pill(im, "GRADUATION WINS", 553, 188, 814, 99, navy, colors[2], 55)
            msg = f"20 seconds upright. The graduate ran {doc['lanes'][2]['metres']:.2f} metres on the flat."
        else:
            pill(im, "NO LEGAL FINISH", 569, 188, 782, 99, navy, gold, 55)
            msg = (
                "All three fell. Now move the Academy graduate from lane three to lane one."
                if heat == 1
                else "Two fields, two falls. How close were the two performances?"
            )
        label(im, msg, 960, 1027, 33, white, 0.5, "Bold", 1810)
        return im

    def detail(self, im, ms):
        """Magnify the actual postures as the main view widens. The ruler stays below."""
        for j, lane in enumerate(self.movies[0].race.lanes):
            x = 49 + 615 * j
            box = im[140:375, x : x + 592]
            color = colors[j]
            cv.addWeighted(box, 0.10, np.full_like(box, navy), 0.90, 0, dst=box)
            fill(box, 0, 0, 9, 235, color)
            fill(box, 251, 206, 323, 3, COLD)
            pose = map_body(lane, ms, 418, 205, self.scale)
            assert (pose[0][:, :, 1].max() + 0.24) * self.scale <= 196
            draw_body(box, "walk", *pose, color, ms / 1000)
            label(box, "DETAIL", 36, 50, 20, COLD)
            label(box, SHORT[0][j], 36, 98, 34, color, face="BlackItalic", width=238)
            label(box, f"Unit {(4, 28, 128)[j]} of 128", 36, 148, 24, white)
            if finished(lane, ms):
                label(box, "Final pose", 36, 190, 23, RED)

    def double(self, ms, stop):
        # Keep both races in a single metric projection. The two panels come
        # from different integrations, even when every displayed pixel agrees.
        s, left = self.magnifier, 6.0
        im = field("THE LANE SWAP", "PAUSED" if stop else "1/5 SPEED", ms, left, s, 1920 / s)
        ground(im[TOP:942], 0, left, s)
        for y in (TOP, 669, 942):
            cv.line(im, (0, y), (1919, y), white, 3, cv.LINE_AA)
        for j, (lane, base) in enumerate(zip(self.twins, (642, 915), strict=True)):
            c = colors[2 if not j else 0]
            hits = contacts(lane, ms)
            x = (lane.position(ms)[0] - left) * s
            show_course(im, lane.e.bars, hits, left, base, s, x)
            draw_body(im, "walk", *map_body(lane, ms, x, base, s), c, ms / 1000)
            fill(im, 15, base - 199, 312, 174, navy)
            fill(im, 15, base - 199, 8, 174, c)
            label(im, f"HEAT {j + 2}   /   LANE {3 - j * 2}", 43, base - 162, 22, COLD)
            label(im, "Academy", 42, base - 116, 41, c, face="BlackItalic")
            digits(im, f"{lane.position(ms)[0]:.3f} m", 43, base - 61, 32)
            if self.hit <= ms < self.hit + 400:
                pill(im, "BAR 2   /   HIT", x + 128, base - 215, 270, 55, navy, RED, 28)
        if stop:
            caption = f"Both runs stopped at {self.stop / 1000:.3f} s."
            detail = f"{len(self.twins[0].q):,} poses per run. Every matched pose was identical."
            msg = "The runners cannot see or touch each other. The new rivals changed the field only."
        else:
            caption = "Same graduate. Different opponents."
            detail = (
                "Did they touch the second bar at the same time?"
                if ms < self.hit
                else f"Both runs register contact at {self.hit / 1000:.2f} s."
            )
            msg = "Two separate simulations. One pose shown every 4 ms of race time."
        fill(im, 322, 156, 1276, 177, navy)
        label(im, caption, 960, 210, 50, gold, 0.5, "BlackItalic", 1198)
        label(im, detail, 960, 282, 34, white, 0.5, "Bold", 1203)
        label(im, msg, 960, 1025, 34, white, 0.5, "Bold", 1805)
        return im


def field(title, tag, ms, left, scale, span):
    im = np.empty((1080, 1920, 3), np.uint8)
    scene(im, 0, left, scale, ms / 1000, False)
    fill(im, 0, 0, 1920, 119, navy)
    fill(im, 0, 114, 1920, 5, gold)
    logo(im, title, "OLYMPIC ACADEMY    /    ARENA REPLAY", 848, 114)
    pill(im, tag, 862, 26, 384, 62, PANEL, MINT, 26)
    label(im, "DEVELOPMENT EXHIBITION", 1270, 35, 21, COLD)
    label(im, "Start 45330110", 1270, 77, 29, white)
    digits(im, f"{ms / 1000:.3f} s", 1876, 56, 51, white, navy, 1.0)
    # Covers the legend for both the normal camera and the close-up.
    fill(im, 0, 944, 268, 32, navy)
    label(im, f"{span:.1f} m view", 27, 960, 20, COLD)
    return im


def verify(folder, show):
    ref = json.loads((HOME / "films" / (NAME + ".json")).read_bytes())
    copy = json.loads((HOME / "films" / (NAME + "-copy.json")).read_bytes())
    assert ref["name"] == NAME and ref["fps"] == 50 and ref["frames"] == show.n
    assert ref["data"] == json.loads(json.dumps(show.evidence))
    assert ref["beats"] == list(map(list, show.beats))
    assert ref["sha256"] == copy["master_sha256"] and ref["frames"] == copy["frames"]
    assert sha(folder / (NAME + ".mp4")) in (copy["copy_sha256"], ref["sha256"])
    print("All three tickets and two independent histories agreed.", show.n, "frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preview", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    show = Show()
    if args.verify:
        verify(args.folder, show)
    else:
        args.folder.mkdir(exist_ok=False, parents=True)
        marks = sorted(
            set(
                [show.highest]
                + [a + (b - a) // 2 for a, b, k, h in show.parts]
                + [165, 490, 1163, show.n - 480, show.n - 248]
            )
        )
        print(show.parts, "QA frames", marks, flush=True)
        if args.preview:
            for i in marks:
                frame = cv.resize(show.frame(i), (960, 540), interpolation=cv.INTER_AREA)
                assert cv.imwrite(str(args.folder / f"{i:04d}.jpg"), frame)
        else:
            encode(
                NAME,
                show.n,
                show.frame,
                show.beats,
                destination=args.folder,
                stills=marks,
                evidence=show.evidence,
            )
