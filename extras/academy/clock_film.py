"""Offline companion to the exploratory paired time-input demonstration."""

import argparse
import csv
import json
from math import ceil
from pathlib import Path

import cv2 as cv
import numpy as np

from actors import actor
from extra_meet import plain
from academy.bell import Heat, Lane
from academy.cinema import (
    AA,
    COLD,
    MINT,
    CHALK,
    audience,
    bar,
    chip,
    colors,
    draw_bar,
    fade,
    gold,
    navy,
    output,
    render_body,
    stadium,
    text,
    title,
    verify_film,
    white,
)
from academy.clock_check import read
from academy.environment import HOME
from academy.projection import Students, poses, ruling
from academy.train import sha
from track import layers

LABELS = ("Normal cue", "Slower cue")


def counts():
    directory = HOME / "evidence/clock"
    read(directory)
    with (directory / "blocks.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["arm"] == "all"]
    assert len(rows) == 16
    summary = {
        k: sum(int(x[k]) for x in rows)
        for k in ("n", "both", "normal_only", "slow_only", "neither", "prefix_changed")
    }
    assert summary["n"] == 2688
    summary["proof"] = sha(directory / "audit.json")
    return summary


class ClockFilm:
    name = "The_Second_Clock"
    lead = 153

    def __init__(self, student):
        self.cast = student
        path, proof = student.source("academy", 128)
        policy = actor(path)
        heat = Heat([Lane(policy, student.race_key, c) for c in (12, 20)])
        heat.finish()
        self.last = heat.tick
        self.lanes = heat.lanes
        self.tapes = [(l.poses, poses(l.poses)) for l in self.lanes]
        a, b = heat.lanes
        np.testing.assert_array_equal(a.poses[:5], b.poses[:5])
        np.testing.assert_array_equal(a.actions[0], b.actions[0])
        assert np.flatnonzero(a.opening[1] != b.opening[1]).tolist() == [17]
        assert not heat.record()["winners"] and a.bars[0]["jump"] and b.bars[0]["hit"] >= 0
        self.summary = counts()
        # Check this offline film against the real SDL rehearsal, which used
        # the live registry instead of the examiner's checkpoint loader.
        actual = json.loads((HOME / "evidence/final-x11.json").read_text())
        assert actual["card"]["key"] == student.race_key
        assert all(actual[k] == v for k, v in plain(heat.record()).items())
        self.evidence = dict(actor=proof, race=heat.record(), summary=self.summary, exploratory=True)
        self.bases = (602, 903)
        self.end = self.lead + ceil(heat.tick / 10)
        self.zoom = self.end + 111
        # Use a common physical time, including the exact first contact sample.
        self.focus = b.bars[0]["hit"]
        self.freeze = self.zoom + 215
        self.report = self.freeze + 90 + 120
        assert self.focus > 215 and min(l.stop for l in self.lanes) > self.focus + 120
        self.total = self.report + 347
        self.beats = [
            (0, "intro"),
            (self.lead, "go"),
            (self.zoom, "tick"),
            (self.freeze, "tick"),
            (self.report, "end"),
        ]
        self.stills = [
            19,
            self.lead + 166,
            self.end + 65,
            self.zoom + 80,
            self.freeze + 5,
            self.report + 152,
        ]
        self.back = stadium(2)
        self.dim = fade(self.back.copy())
        self.close = self.back.copy()
        self.close[344:946] = cv.resize(layers(0)[2][:, :1920], (1920, 602))
        cv.line(self.close, (960, 242), (960, 945), white, 3, AA)
        self.x0, self.s = 443, 56
        for m in range(25):
            x = self.x0 + self.s * m
            if m in (0, 24):
                cv.line(self.back, (x, 345), (x, 944), CHALK, 5, AA)
            else:
                for base in self.bases:
                    cv.line(self.back, (x, base + 9), (x, base + 19), CHALK, 3, AA)
        for m, txt in [(0, "START"), (24, "24 m")] + [
            (h["x"], f"{100 * h['height']:.0f} cm") for h in a.bars
        ]:
            chip(self.back, txt, round(self.x0 + m * self.s) - 76, 305, 152, white, navy, 24)

    def frame(self, i):
        if i >= self.report:
            return self.results(i - self.report)
        if i >= self.zoom:
            return self.inspect(i)
        im = self.back.copy()
        k = max(0, min(self.last, 10 * (i - self.lead)))
        title(
            im,
            "THE SECOND CLOCK",
            self.cast,
            f"ACADEMY   /   {self.cast.seed}   /   {self.cast.race_key}",
        )
        chip(im, f"{k * 0.002:.3f} s", 1558, 29, 300, white, navy, 31)
        prompt = (
            "Same athlete. Change just the clock. Will the jump change?"
            if i < self.lead
            else "Same course and 12 s deadline    /    Different time signals"
            if i < self.end
            else "BOTH OUT    /    Rewind to the first bar"
        )
        chip(im, prompt, 323, 149, 1274, gold, navy, 32)
        for j, (lane, tape, base) in enumerate(zip(self.lanes, self.tapes, self.bases, strict=True)):
            for g in lane.bars:
                draw_bar(
                    im, self.x0 + g["x"] * self.s, base, g["height"], self.s, ruling(g, k, lane.stop)
                )
            x = render_body(im, tape, k, base, self.x0, self.s, colors[j])
            y = base - 175
            cv.rectangle(im, (36, y), (350, base - 12), navy, -1)
            text(im, LABELS[j], 58, y + 34, 31, colors[j], face="BlackItalic")
            if k < lane.stop:
                u = max(0, (k - 1) // 4)
                bar(im, 58, y + 82, 143, colors[j], 1 - u / (lane.clock * 125))
            else:
                text(im, "Hit + fall" if lane.result["hit"] >= 0 else "Fall", 58, y + 82, 30, gold)
            text(im, f"{x:z.2f} m", 58, y + 129, 28, white)
        audience(
            im,
            "The bars at left show the fraction of time the policy sees."
            if i < self.lead
            else "The lower clock counts down as if the race lasts 20 seconds."
            if i < self.end
            else "Distance alone cannot earn a legal finish.",
        )
        return im

    def inspect(self, i):
        im = self.close.copy()
        k = self.focus + min(0, i - self.freeze) + max(0, i - self.freeze - 90)
        hold = self.freeze <= i < self.freeze + 90
        title(im, "FIRST HURDLE    /    12 CM", self.cast, "FREEZE FRAME" if hold else "1/10 SPEED")
        chip(im, f"{k * 0.002:.3f} s", 1558, 29, 300, white, navy, 31)
        chip(im, "Same instant    /    The dots trace the torso", 410, 149, 1100, white, navy, 30)
        for j, (lane, tape) in enumerate(zip(self.lanes, self.tapes, strict=True)):
            view = im[:, j * 960 : (j + 1) * 960]
            chip(view, LABELS[j], 285, 253, 390, colors[j], navy, 32)
            gate = lane.bars[0]
            # Locked scale and camera in both close-ups.
            s = 227
            x0 = 450 - s * gate["x"]
            base = 817
            for z in range(k - 159, k, 12):
                x, y = lane.poses[z, :2]
                p = (round(x0 + s * x), round(base - s * y))
                cv.circle(view, p, 7, navy, -1, AA)
                cv.circle(view, p, 4, white, -1, AA)
            render_body(view, tape, k, base, x0, s, colors[j])
            state = ruling(gate, k, lane.stop)
            draw_bar(view, 450, base, gate["height"], s, state)
            if state:
                chip(
                    view,
                    "LEGAL JUMP" if state == "clear" else "CONTACT",
                    255,
                    860,
                    450,
                    navy,
                    MINT if state == "clear" else gold,
                    29,
                )
        audience(
            im,
            "The slower cue leads to a hit at this instant."
            if hold
            else "The two copies made the same first move. Their later actions diverged.",
        )
        return im

    def results(self, i):
        im = self.dim.copy()
        t = self.summary
        title(im, "THE SECOND CLOCK", self.cast, "EXPLORATORY TEST")
        text(im, "Does the cue change who qualifies?", 100, 207, 57, white, face="BlackItalic")
        text(
            im,
            "112 frozen graduates    /    24 new starts each    /    Same 12 s deadline",
            103,
            288,
            34,
            COLD,
        )
        for j, (caption, key) in enumerate(zip(LABELS, ("normal_only", "slow_only"), strict=True)):
            passed = t["both"] + t[key]
            y = 427 + j * 132
            text(im, caption, 103, y, 44, colors[j])
            bar(im, 478, y, 731, colors[j], passed / t["n"], i / 46, True)
            text(im, f"{passed:,} / {t['n']:,} legal", 1770, y, 34, white, 1.0)
        text(im, "Qualification changed in", 103, 706, 40, white)
        number = t["normal_only"] + t["slow_only"]
        text(im, f"{number:,} pairs", 633, 706, 42, gold, face="BlackItalic")
        text(
            im,
            f"{t['normal_only']:,} passed only with the normal cue.     {t['slow_only']:,} passed only with the slower cue.",
            104,
            807,
            34,
            white,
        )
        audience(im, "A changed jump can leave the race result unchanged.")
        return im


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preview", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    with Students() as student:
        film = ClockFilm(student)
        if args.verify:
            verify_film(film, args.folder)
        else:
            args.folder.mkdir(parents=True, exist_ok=False)
            output(film, args.folder, args.preview)
