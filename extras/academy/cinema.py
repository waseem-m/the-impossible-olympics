"""Project real Academy trajectories at 50 fps. See CAST.md for sample selection."""

import argparse
import json
from pathlib import Path
import subprocess
import cv2 as cv
import numpy as np
from extra_meet import plain
from academy.projection import Students, DAYS, ARMS, NAMES, commands, graduation, winners, ruling
from academy.train import sha
from art27 import ink
from lens_extra import (
    marque,
    chip,
    athlete,
    navy,
    gold,
    colors,
    slash,
    white,
    RED,
    COLD,
    MINT,
    AA,
    typefit as text,
    draw_bar,
)
from movies_extra import encode
from track import layers

FPS = 50
CHALK = ink("fff7ed")
SHADOW = ink("123259")
AGE = ("Balance", "Recovery", "Running", "Graduation")
BLUE = colors[1]


def stadium(n):
    """One continuous track with a side-on camera and space for the audience prompt."""
    im = np.empty((1080, 1920, 3), np.uint8)
    im[:] = navy
    sky, wall, clay = layers(0)
    top = 344 if n == 2 else 370
    # Retain the illustrated stand and the cheering crowd.
    im[: top - 52] = cv.resize(sky[87:], (1920, top - 52), interpolation=cv.INTER_AREA)
    im[top - 52 : top] = cv.resize(wall[:, :1920], (1920, 52), interpolation=cv.INTER_AREA)
    im[top:946] = cv.resize(clay[:, :1920], (1920, 946 - top))
    for y in np.linspace(top, 946, n + 1, dtype=int):
        cv.line(im, (0, y), (1919, y), CHALK, 4, AA)
    return im


def title(im, name, student, extra):
    marque(im, name, "THE OLYMPIC ACADEMY", 789)
    chip(im, "PILOT" if student.pilot else "DEVELOPMENT", 830, 29, 275, white, navy, 24)
    chip(im, extra, 1122, 29, 403, COLD, navy, 24)


def clock(im, tick, scale=""):
    slash(im, 1547, 3, 412, 103, navy, 38)
    text(im, f"{tick / 500:.2f} s", 1872, 54, 47, white, 1.0, "BlackItalic", 217)
    text(im, scale, 1614, 54, 21, gold, width=80)


def render_body(im, lane, k, base, x0, s, tint):
    q, pose = lane
    j = min(k, len(q) - 1)
    x = x0 + s * q[j, 0]
    athlete(im, "walk", pose[j] * [s, -s] + [x0, base], tint, s, base, x, j / 500.0)
    return q[j, 0]


def fade(im):
    im[:946] = cv.addWeighted(
        im[:946], 0.15, np.broadcast_to(np.array(navy, np.uint8), im[:946].shape).copy(), 0.85, 0.0
    )
    return im


def audience(im, message):
    text(im, message, 960, 1014, 37, white, 0.5, "Black", 1790)


def bar(im, x, y, extent, c, ratio, progress=1.0, large=False):
    height = 32 if large else 23
    cv.rectangle(im, (x, y - height // 2), (x + extent, y + height // 2), SHADOW, -1)
    part = round(ratio * extent * np.clip(progress, 0, 1))
    if part:
        cv.rectangle(im, (x, y - height // 2), (x + part, y + height // 2), c, -1)
    text(im, f"{ratio:.1%}", x + extent + 18, y, 33 if large else 29, c, width=123)


def flag(im, x, y, caption, accent):
    chip(im, caption, x, y, 261, accent, navy, 30)
    cv.circle(im, (x + 28, y + 22), 7, accent, -1, AA)


class Lights:
    name = "Red_Light_Green_Light"
    wait, go, hold = 73, 150, 85  # Per age, with a longer first explanation.
    block = wait + go + hold
    lead = 95
    report = lead + len(DAYS) * block
    total = report + 360

    def __init__(self, student, folder=None):
        self.cast = student
        self.proof, self.tapes = zip(*(student.instructions(u) for u in DAYS), strict=True)
        self.summary = commands(student, self.proof, folder)
        for group in self.tapes:
            for q, _ in group:
                np.testing.assert_array_equal(q[0], self.tapes[0][0][0][0])
        self.evidence = dict(tapes=self.proof, summary=self.summary)
        self.back = stadium(2)
        self.dim = fade(self.back.copy())
        self.bases = (597, 900)
        # Lock the two-lane scale across all ages. Keep even backward falls on screen.
        left = min(-0.75, *[float(p[..., 0].min()) - 0.3 for t in self.tapes for _, p in t])
        right = max(6.55, *[float(p[..., 0].max()) + 0.3 for t in self.tapes for _, p in t])
        # Leave space for the illustrated helmet above the highest recorded
        # capsule. Keep the same camera even when the go trial turns backwards.
        height = max(float(p[..., 1].max()) + 0.24 for t in self.tapes for _, p in t)
        self.s = min(142.0, 1532 / (right - left), 242 / height)
        self.x = round(329 - left * self.s + 0.25 * (1532 - (right - left) * self.s))
        self.stills = [
            0,
            self.lead + self.wait + 80,
            self.lead + self.block - 10,
            self.lead + 2 * self.block + self.wait + 122,
            self.report - 1,
            self.report + 233,
        ]
        self.beats = [(0, "intro"), (self.report, "end")]
        for j in range(4):
            t = self.lead + j * self.block + self.wait
            self.beats.extend(((t - 39, "tick"), (t, "go"), (t + self.go, "tick")))
        self.beats.sort()
        self.station()

    def station(self):
        im = self.back
        x, s = self.x, self.s
        for j, base in enumerate(self.bases):
            for m in range(-12, 30):
                u = round(x + s * m)
                if 307 < u < 1885:
                    cv.line(im, (u, base + 11), (u, base + 25), CHALK, 3, AA)
            if not j:
                lo, hi = round(x - 0.6 * s), round(x + 0.6 * s)
                cv.line(im, (lo, base + 13), (hi, base + 13), navy, 17, AA)
                cv.line(im, (lo, base + 13), (hi, base + 13), gold, 9, AA)
                for k in lo, hi:
                    cv.line(im, (k, base + 5), (k, base + 23), gold, 5, AA)
            else:
                at = round(x + 6 * s)
                cv.line(im, (at, base - 175), (at, base + 3), white, 5, AA)
                for m in range(2):
                    for i in range(12):
                        a = at + 12 * m
                        y = base - i * 12
                        cv.rectangle(
                            im, (a, y), (a + 12, y - 12), white if (i + m) % 2 == 0 else navy, -1
                        )
                chip(im, "6 m", at - 48, base + 3, 116, white, navy, 24)
            cv.line(im, (x, base - 21), (x, base + 26), white, 6, AA)

    def score(self, i):
        im = self.dim.copy()
        ds = self.summary
        n = ds["seeds"] * ds["starts"]
        title(im, "RED LIGHT, GREEN LIGHT", self.cast, "ACADEMY COACH")
        text(im, "Could they obey both commands?", 105, 202, 62, white, face="BlackItalic")
        text(
            im,
            f"{ds['seeds']} students on the same {ds['starts']} starts at each age",
            105,
            280,
            34,
            COLD,
        )
        for j, (label, c) in enumerate((("STAY", RED), ("GO", MINT), ("BOTH", gold))):
            x = 535 + 452 * j
            text(im, label, x, 381, 29, c)
            for k, r in enumerate(ds["counts"]):
                y = 481 + k * 115
                if j == 0:
                    text(im, AGE[k], 105, y, 38, white)
                bar(im, x, y, 273, c, r[("red", "green", "both")[j]] / n, (i - 14 * k) / 36, True)
        audience(im, "Both means the same student passed both tests from the same starting pose.")
        return im

    def frame(self, i):
        if i >= self.report:
            return self.score(i - self.report)
        age, offset = divmod(max(i - self.lead, 0), self.block)
        local = offset - self.wait
        k = max(0, min(1500, local * 10))
        im = self.back.copy()
        step = self.proof[age]
        title(im, "RED LIGHT, GREEN LIGHT", self.cast, f"STUDENT {step['seed']}   /   {step['key']}")
        clock(im, k, "1x" if 0 <= local < self.go else "HOLD")
        name = AGE[age].upper()
        amount = step["decisions"] / 1e6
        chip(
            im,
            f"{age + 1} / 4     AFTER {name}      •      {amount:.2f} M DECISIONS",
            422,
            138,
            1076,
            gold,
            navy,
            32,
        )
        m = step["metrics"]
        for j, (lane, base, color, t) in enumerate(
            zip(self.tapes[age], self.bases, (RED, MINT), ("red", "green"), strict=True)
        ):
            y = base - 199
            message = ("STAY", "GO")[j]
            flag(im, 35, y, message, color)
            x = render_body(im, lane, k, base, self.x, self.s, BLUE)
            chip(im, f"{x:z.2f} m", 35, y + 52, 261, white, navy, 30)
            done = k >= m[t + "_end"]
            if done:
                status = (
                    "Passed"
                    if m[t]
                    else "Fell"
                    if m[t + "_fall"]
                    else "Short of 6 m"
                    if j
                    else m["why"]
                )
                chip(im, status.upper(), 35, y + 104, 261, navy, MINT if m[t] else gold, 25)
        if i < self.lead:
            note = "Same student, same start. The only change is the command."
        elif k == 1500:
            note = (
                "Who can pass both? Let’s see the whole class."
                if age == 3
                else "Same student, next checkpoint. Will the earlier skill survive?"
            )
        else:
            note = "Finish steady in the gold zone or run 6 m in 3 seconds and stay upright."
        audience(im, note)
        return im


def near(q, gate):
    """Align the close-up at first torso crossing, or nearest point if unreached."""
    if gate["cross"] >= 0:
        return gate["cross"]
    return int(np.argmin(abs(q[:, 0] - gate["x"])))


def status_at(row, k):
    if k >= row["stop"]:
        return {
            "pass": "Legal finish",
            "contact": "Hit",
            "fall": "Fell",
            "timeout": "Time up",
            "invalid": "Missed jump",
        }[row["status"]]
    if 0 <= row["hit"] <= k:
        return "Hit"
    return None


class Diploma:
    name = "Graduation_Day"
    wait = 148

    def __init__(self, students, source=None):
        self.cast = students
        hits = [students.run(a) for a in ARMS[:3]]
        self.proof = [r for r, _, _ in hits]
        self.tapes = [(q, p) for _, q, p in hits]
        for q, _ in self.tapes:
            np.testing.assert_array_equal(self.tapes[0][0][0], q[0])
        self.bars = self.proof[0]["bars"]
        self.won, self.when = winners(self.proof)
        self.summary = graduation(students.pilot, source)
        self.focus = [near(q, r["bars"][0]) for r, q, _ in hits]
        self.evidence = dict(
            tapes=self.proof,
            winners=self.won,
            finish=self.when,
            aligned_at=self.focus,
            summary=self.summary,
        )
        self.last = max(r["metrics"]["stop"] for r in self.proof)
        self.end = self.wait + (self.last + 9) // 10
        self.close = self.end + 139
        self.report = self.close + 369
        self.total = self.report + 400
        self.stills = [
            0,
            self.wait + self.focus[0] // 10,
            self.end + 40,
            self.close + 109,
            self.close + 276,
            self.report + 241,
        ]
        self.beats = [
            (0, "intro"),
            (self.wait - 50, "tick"),
            (self.wait - 25, "tick"),
            (self.wait, "go"),
            (self.end, "end"),
            (self.close, "intro"),
            (self.report, "end"),
        ]
        self.bases = (522, 714, 906)
        self.back = stadium(3)
        self.dim = fade(self.back.copy())
        self.zoom = self.back.copy()
        self.zoom[370:946] = cv.resize(layers(0)[2][:, :1920], (1920, 576))
        for x in (640, 1280):
            cv.line(self.zoom, (x, 273), (x, 944), CHALK, 3, AA)
        # The full race has a shared scale. First-obstacle replays use three
        # local cameras, aligned to a physical event, with one common zoom.
        nose = max(float(abs(p[..., 0] - q[:, 0, None, None]).max()) for q, p in self.tapes)
        self.mag = min(204.0, 230 / (nose + 0.19))
        self.x = 350
        self.s = 60
        self.paint()

    def paint(self):
        im, x, s = self.back, self.x, self.s
        for m in range(25):
            u = x + m * s
            if m in (0, 24):
                cv.line(im, (u, 370), (u, 945), CHALK, 6, AA)
            else:
                for h in self.bases:
                    cv.line(im, (u, h + 11), (u, h + 23), CHALK, 3, AA)
        for i in range(48):
            for t in range(2):
                a, b = x + 24 * s + 12 * t, 370 + 12 * i
                cv.rectangle(im, (a, b), (a + 12, b + 12), white if (i + t) % 2 == 0 else navy, -1)
        for m, txt in [(0, "START"), (24, "24 m")] + [
            (g["x"], f"{g['height'] * 100:.0f} cm") for g in self.bars
        ]:
            chip(im, txt, round(x + s * m) - 84, 315, 168, white, navy, 25)

    def standings(self, i):
        im = self.dim.copy()
        ds = self.summary
        n = ds["seeds"] * ds["starts"]
        title(im, "GRADUATION DAY", self.cast, "ALL SEVEN COACHES")
        text(im, "Who finished legally?", 97, 182, 57, white, face="BlackItalic")
        text(
            im,
            f"{ds['seeds']} students per coach   /   {ds['starts']} matched starts per student",
            97,
            252,
            32,
            COLD,
        )
        text(im, "0%", 542, 331, 24, COLD)
        text(im, "100%", 1352, 331, 24, COLD, 1.0)
        text(im, "PASSES", 1750, 331, 24, COLD, 1.0)
        for j, (name, counts) in enumerate(ds["counts"].items()):
            total = sum(counts)
            y = 393 + 77 * j
            color = colors[j] if j < 3 else MINT
            text(im, name, 99, y, 37, white)
            bar(im, 542, y, 810, color, total / n, (i - j * 11) / 48, True)
            text(im, f"{total:,} / {n:,}", 1750, y, 30, white, 1.0)
        audience(
            im, "A different start can change the result. The students are the independent repeats."
        )
        return im

    def inspection(self, i):
        im = self.zoom.copy()
        title(im, "THE FIRST HURDLE", self.cast, "ALIGNED REPLAYS")
        chip(im, "1/5 SPEED" if i < 245 else "RULINGS", 1571, 29, 302, gold, navy, 25)
        h = self.bars[0]["height"]
        chip(
            im,
            f"BAR ONE    /    {h * 100:.0f} cm     •     SEPARATE CLOCKS",
            459,
            141,
            998,
            white,
            navy,
            29,
        )
        for j, (lane, r, centre) in enumerate(zip(self.tapes, self.proof, self.focus, strict=True)):
            gate = r["bars"][0]
            view = im[:, 640 * j : 640 * (j + 1)]
            q, _ = lane
            k = max(0, min(len(q) - 1, centre + (min(i, 245) - 94) * 2))
            base, s = 813, self.mag
            x0 = 316 + 71 * np.tanh((q[k, 0] - gate["x"]) * 1.5) - s * q[k, 0]
            x = x0 + s * gate["x"]
            c = colors[j]
            flag(view, 65, 262, NAMES[r["arm"]], c)
            chip(view, f"{k / 500:.3f} s", 340, 262, 219, white, navy, 27)
            for z in range(-12, 25):
                a = round(x0 + s * z)
                cv.line(view, (a, base + 9), (a, base + 23), white, 4, AA)
            start = max(0, k - 140)
            for z in range(start, k, 13):
                p = (round(x0 + s * q[z, 0]), round(base - s * q[z, 1]))
                cv.circle(view, p, 6, navy, -1, AA)
                cv.circle(view, p, 4, white, -1, AA)
            render_body(view, lane, k, base, x0, s, c)
            state = ruling(gate, k, r["metrics"]["stop"])
            draw_bar(view, x, base, h, s, state)
            if i >= 245:
                state = ruling(gate, r["metrics"]["stop"], r["metrics"]["stop"])
                label = dict(clear="CLEAN JUMP", hit="HIT THE BAR", miss="NO PASS")[state]
                chip(view, label, 140, 840, 360, navy, MINT if state == "clear" else gold, 29)
                note = (
                    f"Contact at {gate['hit'] / 500:.3f} s"
                    if state == "hit"
                    else f"{gate['flight']:.3f} s flight"
                    if state == "clear"
                    else "Did not reach"
                    if gate["cross"] < 0
                    else "Jump test failed"
                )
                chip(view, note, 140, 890, 360, white, navy, 24)
            elif state == "hit":
                chip(view, "CONTACT", 170, 864, 300, navy, gold, 30)
            elif state == "clear":
                chip(view, "CLEARED", 170, 864, 300, navy, MINT, 30)
        audience(
            im,
            "Clips align at the first torso crossing or closest approach."
            if i < 245
            else "A clean jump needs flight, full clearance and a stable landing.",
        )
        return im

    def frame(self, i):
        if i >= self.report:
            return self.standings(i - self.report)
        if i >= self.close:
            return self.inspection(i - self.close)
        im = self.back.copy()
        k = max(0, min(self.last, (i - self.wait) * 10))
        title(im, "GRADUATION DAY", self.cast, f"STUDENT {self.cast.seed}   /   {self.cast.race_key}")
        clock(im, k, "1x" if self.wait <= i < self.end else "HOLD")
        if i < self.wait:
            banner = "Pick a coach. Who gets over all three?"
        elif i < self.end:
            banner = "24 METRES     •     THREE CLEAN JUMPS     •     12 s LIMIT"
        elif self.won:
            top = " + ".join(self.won)
            banner = (
                "WINNER" if len(self.won) == 1 else "SHARED GOLD"
            ) + f"     /     {top}     /     {self.when / 500:.3f} s"
        else:
            banner = "NO LEGAL FINISH     /     NO GOLD"
        chip(im, banner, 383, 149, 1154, gold, navy, 34)
        for j, (lane, r, base) in enumerate(zip(self.tapes, self.proof, self.bases, strict=True)):
            m = r["metrics"]
            color = colors[j]
            flag(im, 39, base - 119, NAMES[r["arm"]], color)
            for b in r["bars"]:
                at = self.x + self.s * b["x"]
                state = ruling(b, k, m["stop"])
                draw_bar(im, at, base, b["height"], self.s, state)
                if state and (state != "miss" or b["cross"] >= 0):
                    cv.circle(im, (round(at), base + 19), 9, navy, -1, AA)
                    cv.circle(
                        im, (round(at), base + 19), 6, MINT if state == "clear" else RED, -1, AA
                    )
            x = render_body(im, lane, k, base, self.x, self.s, color)
            verdict = status_at(m, k)
            if verdict:
                status = f"{m['finish'] / 500:.3f} s" if m["success"] else verdict
                chip(im, status, 39, base - 67, 261, navy, MINT if m["success"] else gold, 27)
            else:
                chip(im, f"{x:z.2f} m", 39, base - 67, 261, white, navy, 26)
        if i < self.wait:
            msg = f"Same starting pose. Same {self.proof[0]['decisions'] / 1e6:.2f} million practice decisions."
        elif i < self.end:
            msg = "Green marks a legal jump. A hit rules out a medal. The athlete can keep moving."
        else:
            msg = "One start, chosen in advance. Let’s inspect the first obstacle."
        audience(im, msg)
        return im


def output(film, target, preview):
    if preview:
        grid = [
            cv.resize(film.frame(i), (768, 432), interpolation=cv.INTER_AREA) for i in film.stills
        ]
        mosaic = np.vstack([np.hstack(grid[k : k + 2]) for k in range(0, len(grid), 2)])
        assert cv.imwrite(str(target / (film.name + ".jpg")), mosaic, [cv.IMWRITE_JPEG_QUALITY, 94])
    else:
        encode(
            film.name,
            film.total,
            film.frame,
            film.beats,
            destination=target,
            stills=film.stills,
            evidence=film.evidence,
        )


def verify_film(film, folder):
    name = film.name
    official = json.loads((folder / (name + ".json")).read_text())
    copy = folder / (name + "-copy.json")
    expected = official["sha256"]
    if copy.exists():
        record = json.loads(copy.read_text())
        assert record["master_sha256"] == expected and record["frames"] == film.total
        expected = record["copy_sha256"]
    assert sha(folder / (name + ".mp4")) == expected
    assert official["frames"] == film.total and official["fps"] == FPS
    assert plain(film.evidence) == official["data"]
    assert json.loads(json.dumps(film.beats)) == official["beats"]
    video, audio = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-of",
                "json",
                "-show_entries",
                "stream=codec_name,r_frame_rate,width,height,nb_frames,duration",
                folder / (name + ".mp4"),
            ]
        )
    )["streams"]
    assert video["codec_name"] == "h264" and video["r_frame_rate"] == "50/1"
    assert (video["width"], video["height"]) == ((1280, 720) if copy.exists() else (1920, 1080))
    assert int(video["nb_frames"]) == film.total == round(float(video["duration"]) * FPS)
    assert audio["codec_name"] == "aac" and abs(float(audio["duration"]) - film.total / FPS) < 0.04
    print("Verified", name, official["frames"], "frames and all simulation digests", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--film", choices=("commands", "graduation", "both"), default="both")
    p.add_argument("--library", type=Path)
    p.add_argument("--signals", type=Path)
    p.add_argument("--exam", type=Path)
    p.add_argument("--pilot", action="store_true")
    action = p.add_mutually_exclusive_group()
    action.add_argument("--preview", action="store_true")
    action.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.pilot and not args.preview:
        p.error("Pilot tests produce preview frames only.")
    if not args.verify:
        args.folder.mkdir(parents=True, exist_ok=False)
    with Students(args.pilot, args.library) as s:
        jobs = {"commands": (Lights, args.signals), "graduation": (Diploma, args.exam)}
        for key, (builder, stats) in jobs.items():
            if args.film in (key, "both"):
                video = builder(s, stats)
                if args.verify:
                    verify_film(video, args.folder)
                else:
                    output(video, args.folder, args.preview)
