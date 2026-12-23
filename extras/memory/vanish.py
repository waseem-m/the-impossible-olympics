"""The vanishing hurdle. Three explicitly selected resets, then the full cohort."""
import argparse
import csv
import gzip
from pathlib import Path

import cv2 as cv
import numpy as np
from academy.cinema import (
    AA, COLD, MINT, RED, audience, bar, chip, clock, colors, draw_bar, fade, gold,
    navy, output, render_body, stadium, text, title, verify_film, white,
)
from academy.projection import Students, poses
from academy.train import sha
from lens_extra import slash
from memory.crossing import simulate

DATA = Path(__file__).resolve().parent / "evidence/crossing"
MODES = ("solid", "projected", "empty")
LABELS = ("Solid bar", "Hologram", "Empty track")
EXPLAIN = ("Sees it   /   can hit it", "Sees it   /   passes through", "No signal   /   no contact")
X0, SCALE, BASES = 413, 86, (545, 736, 927)


def clips():
    groups = {}
    with gzip.open(DATA / "trials.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            if r["arm"] == "academy" and int(r["legal_at_cue"]) and r["mode"] in MODES:
                groups.setdefault((int(r["seed"]), int(r["key"])), []).append(r)
    assert len(groups) == 596
    counts = np.array([[int(r["arrive"]) for r in rows] for rows in groups.values()]).sum(axis=0)
    assert counts.tolist() == [135, 227, 281]
    selection = []
    for goal in ([0, 1, 1], [0, 0, 1], [0, 0, 0]):
        for (seed, key), block in sorted(groups.items()):
            if [int(r["arrive"]) for r in block] != goal:
                continue
            ticks = [int(r["arrival" if v else "fall"]) for r, v in zip(block, goal)]
            if int(block[0]["cue"]) >= 2200 or min(ticks) <= 0 or max(ticks) >= 4000:
                continue
            if bool(goal[1]) != (int(block[0]["second_hit"]) >= 0):
                continue
            if not goal[2] and min(float(r["metres"]) for r in block) < 9.75:
                continue
            selection.append((seed, key, block, ticks))
            break
    assert len(selection) == 3
    return selection, counts.tolist()


def capture(source, key, expected, stops):
    lanes, records = [], []
    for mode, r, stop in zip(MODES, expected, stops, strict=True):
        data, q, _, _ = simulate(source, key, mode)
        assert data["trace"] == r["trace"] and data["arrive"] == int(r["arrive"])
        assert stop == data["arrival" if data["arrive"] else "fall"] and stop < len(q)
        lanes.append((q[:stop+1], poses(q[:stop+1])))
        records.append(data)
    cue = records[0]["cue"]
    for lane in lanes[1:]:
        np.testing.assert_array_equal(lane[0][:cue+1], lanes[0][0][:cue+1])
    return lanes, records, cue


def background():
    im = stadium(3)
    for m in (6, 13, 15):
        x = X0 + m*SCALE
        for y in range(371, 940, 20):
            cv.line(im, (x, y), (x, y+11), white, 4 if m == 15 else 2, AA)
        chip(im, {6:"BAR 1", 13:"BAR 2", 15:"15 m"}[m], x-79, 311, 158, navy, white, 23)
    for label, why, base, c in zip(LABELS, EXPLAIN, BASES, colors):
        slash(im, 20, base - 141, 293, 115, navy, 24)
        text(im, label, 50, base - 107, 32, c, face="BlackItalic", width=232)
        text(im, why, 46, base - 65, 20, white, width=232)
    return im


def detail(im, lane, k, base, height, n, hit):
    """Redraw the same MuJoCo feet at three times the scale, locked on 13 m."""
    patch = im[base-156:base+8, 467:1073]
    width = patch.shape[1]
    middle = width // 2
    ground = 145
    patch[:] = navy
    cv.line(patch, (0, ground+2), (width-1, ground+2), COLD, 2, AA)
    if n == 0:
        draw_bar(patch, middle, ground, height, 3*SCALE, "hit" if hit else None)
    elif n == 1:
        top = ground-round(height*3*SCALE)
        for z in range(top, ground, 8):
            cv.line(patch, (middle-14,z), (middle+14,z), colors[1], 3, AA)
        cv.rectangle(patch, (middle-14, top), (middle+14, ground), white, 2, AA)
    render_body(patch, lane, k, ground, middle-13*3*SCALE, 3*SCALE, colors[n])
    cv.rectangle(patch, (1, 1), (width-2, 162), colors[n], 3, AA)
    text(patch, "3×", width-18, 26, 23, white, 1., "BlackItalic")


class Vanish:
    name = "The_Vanishing_Hurdle"
    pilot = False

    def __init__(self):
        examples, self.counts = clips()
        self.back = background()
        self.plain = fade(stadium(3))
        self.beats = [(0, "intro")]
        self.excerpts = []
        self.slow = set()
        self.stills = [26]
        t = 203
        shots = []
        for seed, key, block, stops in examples:
            with Students(seed=seed) as student:
                source, proof = student.source("academy", 128)
                lanes, records, cue = capture(source, key, block, stops)
            # Freeze at a real sensor decision. Slow the first impact to 1/5 speed.
            ticks = list(range(0, cue, 10)) + [cue] * 102
            restart = t + len(ticks)
            hit = records[0]["second_hit"]
            if hit >= 0:
                lo, hi = hit - 124, hit + 126
                assert cue < lo and hi < min(stops)
                ticks += list(range(cue, lo, 10))
                self.slow.update(range(t+len(ticks), t+len(ticks)+125))
                ticks += list(range(lo, hi, 2)) + list(range(hi, max(stops), 10))
                self.beats.append((t + ticks.index(hit), 2))
            else:
                ticks += list(range(cue, max(stops), 10))
            ticks += [max(stops)] * 111
            shots.append(dict(student=proof, key=key, stops=stops, cue=cue, trials=records))
            self.excerpts.append((t, lanes, records, ticks, cue))
            self.beats.extend([(t, "go"), (restart - 102, "tick"), (restart, 1)])
            self.stills.extend([restart - 40, t + len(ticks) - 63])
            t += len(ticks)
        self.end = t
        self.total = t + 360
        self.stills.append(self.total - 84)
        self.beats.append((self.end, "end"))
        self.beats.sort()
        self.evidence = dict(examples=shots, selection="outcome-selected illustrations",
                             arrival_counts=self.counts, data=sha(DATA / "trials.csv.gz"))

    def slate(self, i):
        im = self.plain.copy()
        top = i < self.end
        chip(im, "DEVELOPMENT    /    ACADEMY", 72, 64, 571, gold, navy, 27)
        text(im, "The vanishing hurdle" if top else "Who reached 15 m upright?",
             81, 223, 84, white, face="BlackItalic", width=1742)
        intro = "One trained biped. Same start. We change only the second obstacle."
        outro = "596 starts with a secure first clearance when bar two came into view."
        text(im, intro if top else outro, 86, 341, 41, COLD, width=1736)
        for j, (label, c) in enumerate(zip(LABELS, colors)):
            y = 495 + j * 137
            chip(im, label, 93, y - 24, 356, navy, c, 31)
            if top:
                text(im, EXPLAIN[j], 535, y, 42, white, width=1120)
            else:
                bar(im, 518, y, 884, c, self.counts[j]/596, (i-self.end)/66., True)
                text(im, f"{self.counts[j]} / 596", 1806, y, 37, white, 1., width=239)
        text(im, "Three examples chosen by outcome. Predict who reaches 15 m upright." if top else
             "315 still fell on empty track. Collisions explain only part of the loss.",
             88, 889, 36, gold, width=1738)
        audience(im, "Which lane would you back?" if top else
                 "15 trained athletes contributed these starts. Each faced all three conditions.")
        return im

    def frame(self, i):
        if i < self.excerpts[0][0] or i >= self.end:
            return self.slate(i)
        j = max(n for n, shot in enumerate(self.excerpts) if shot[0] <= i)
        start, lanes, records, ticks, cue = self.excerpts[j]
        k = ticks[i - start]
        r = records[0]
        im = self.back.copy()
        title(im, "The vanishing hurdle", self, f"REPLAY {j+1}    /    {r['key']}")
        clock(im, k, "HOLD" if k in (cue, ticks[-1]) else ("1/5" if i in self.slow else ""))
        if i in self.slow:
            hit = records[0]["second_hit"]
            chip(im, "CONTACT" if k >= hit else "SLOW MOTION    /    1:5", 707, 169, 506,
                 navy, RED if k >= hit else white, 31)
        for n, (lane, data, base, tint) in enumerate(zip(lanes, records, BASES, colors)):
            stop = len(lane[0]) - 1
            draw_bar(im, X0 + 6*SCALE, base, r["h1"]/100, SCALE, "clear" if k >= r["first_check"] else None)
            x = X0 + 13*SCALE
            if n == 0:
                hit = 0 <= data["second_hit"] <= k
                draw_bar(im, x, base, r["h2"]/100, SCALE, "hit" if hit else None)
            elif n == 1:
                h = round(r["h2"]*.01*SCALE)
                # Luminous projection, same height and width as the contact box.
                pad = im[base-h-12:base+7, x-20:x+20]
                glow = np.zeros_like(pad)
                cv.rectangle(glow, (10, 7), (30, h+12), colors[1], -1)
                cv.addWeighted(pad, 1., cv.GaussianBlur(glow, (17, 17), 0), .72, 0., pad)
                cv.line(im, (x-18, base), (x+18, base), navy, 5, AA)
                cv.line(im, (x-15, base), (x+15, base), COLD, 3, AA)
                cv.rectangle(im, (x-5,base-h), (x+5,base), white, 2, AA)
                for z in range(base-h, base, 6):
                    cv.line(im, (x-7,z), (x+7,z), colors[1], 2, AA)
                z = base - k // 18 % (h+1)
                cv.line(im, (x-9,z), (x+9,z), white, 3, AA)
            render_body(im, lane, k, base, X0, SCALE, tint)
            if i in self.slow:
                detail(im, lane, k, base, r["h2"]/100, n, n == 0 and 0 <= r["second_hit"] <= k)
            if k >= stop:
                success = data["arrive"]
                chip(im, "15 m" if success else "FALL", 1791, base-106, 119,
                     navy, MINT if success else RED, 24)
        if k == cue:
            chip(im, "FIRST JUMP LEGAL    /    SECOND CUE NOW", 460, 168, 1000, navy, gold, 33)
        if k == ticks[-1]:
            msg = ("The solid hurdle stopped this runner. Both other lanes reached 15 m.",
                   "No impact in either upper lane. Blanking the signal changed the outcome.",
                   "Even on empty ground this landing ended in a fall.")[j]
        elif i in self.slow:
            msg = "Watch the feet. The upper lane hits a solid bar. The middle lane sees a projection."
        elif k == cue:
            msg = "Same pose up to this decision. Which lanes will reach 15 m?"
        else:
            msg = "Each lane stops at the first fall or the 15 m line. No medal is being awarded."
        audience(im, msg)
        return im


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    m = p.add_mutually_exclusive_group()
    m.add_argument("--preview", action="store_true")
    m.add_argument("--verify", action="store_true")
    a = p.parse_args()
    film = Vanish()
    if a.verify:
        verify_film(film, a.dest)
    else:
        a.dest.mkdir(parents=True, exist_ok=False)
        output(film, a.dest, a.preview)
