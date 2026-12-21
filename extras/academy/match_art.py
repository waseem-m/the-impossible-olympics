"""Academy finals in the live stadium. The field is fixed to world metres."""

from functools import lru_cache
from math import ceil

import cv2 as cv
import numpy as np

from academy.exam import centres
from academy.environment import layout
from arena_runtime.graphics import (
    Canvas,
    draw_body,
    label,
    logo,
    pill,
    fill,
    COLD,
    MINT,
    RED,
    PANEL,
    CARD,
    INK,
    STEEL,
    QUIET,
    gold,
    colors,
    white,
    navy,
)
from arena_runtime.surface import TOP, RAIL, ground, scene, digits
from arena_runtime.broadcast import show_course

M = 58
LEFT = -6.75
BASES = {2: (638, 911), 3: (558, 740, 922)}
STATUS = {
    "pass": "Legal finish",
    "fall": "Fall",
    "contact": "Bar contact",
    "invalid": "Invalid jump",
    "timeout": "Out of time",
}


def outcome(row):
    if row["fall"] >= 0 and row["hit"] >= 0:
        return "Hit + fall"
    return STATUS[row["status"]]


@lru_cache(2)
def course(count):
    """A static camera. Draw the same distances on both layouts."""
    im = np.full((1080, 1920, 3), navy, np.uint8)
    scene(im, 0, LEFT, M, 0, False)
    ground(im[TOP:RAIL], 0, LEFT, M)
    fill(im, 0, RAIL, 1920, 36, INK)
    for j in range(count + 1):
        fill(im, 0, TOP + j * ((RAIL - TOP) // count) - 1, 1920, 3, white)
    for m in range(25):
        x = round((m - LEFT) * M)
        if m in (0, 24):
            fill(im, x - 2, TOP, 5, RAIL - TOP, white)
            if m:
                for j in range(0, RAIL - TOP - 9, 10):
                    fill(im, x + 3, TOP + j, 20, 10, white)
                    fill(im, x + 3 + 10 * ((j // 10) % 2), TOP + j, 10, 10, INK)
        else:
            for b in BASES[count]:
                cv.line(im, (x, b - 7), (x + 2, b - (20 if m % 5 else 35)), white, 2, cv.LINE_AA)
        if m % 5 == 0 or m == 24:
            digits(im, f"{m} m", x, 960, 22, gold if m in (0, 24) else white, INK, 0.5)
    logo(im, "ACADEMY FINALS", w=716, h=118)
    return im


def explanation(card):
    if card.twin:
        return (
            "Will the same student make a different jump?",
            "Only the time signal changes. Both copies get the same 12 seconds.",
        )
    return (
        "Whose practice will pay off?",
        "Fastest legal time wins. Clear every bar in flight, land and stay upright.",
    )


def name(card, i):
    return ("Normal cue", "Slower cue")[i] if card.twin else card.field[i]


def verdict(d):
    winners = d.heat.record()["winners"]
    if not winners:
        return "No legal finish"
    if len(winners) == 1:
        return name(d.card, winners[0] - 1) + " wins"
    return "Shared win   /   " + " + ".join(name(d.card, i - 1) for i in winners)


def tag(bar):
    if bar["jump"]:
        return "Legal", MINT
    if bar["hit"] >= 0:
        return "Hit", RED
    if bar["cross"] < 0:
        return "Unreached", QUIET
    if not bar["clean"]:
        return "Short", gold
    if bar["flight"] < 0.08:
        return "No flight" if not bar["flight"] else "Brief flight", gold
    if not bar["stable"]:
        return "Landing", gold
    return "Invalid", gold


class Field(Canvas):
    def warm(self):
        for count in (2, 3):
            course(count)

    def draw(self, d):
        if d.screen == "home":
            self.menu(d)
        elif d.screen == "results":
            self.board(d)
        else:
            self.track(d)
        if d.error:
            pill(self.im, d.error + "    /    Click to dismiss", 104, 811, 1712, 92, INK, RED, 28)
        return self.im

    def action(self, caption, key, box, active=False, accent=None, size=24):
        self.button(caption, box, "key", key, accent=accent, on=active, size=size)

    def banner(self, d):
        im = self.begin(0)
        logo(im, d.card.title, "THE OLYMPIC ACADEMY", 823, 151)
        pill(im, "DEVELOPMENT     /     LIVE LAB", 1424, 45, 437, 59, navy, MINT, 23)
        return im

    def menu(self, d):
        im = self.banner(d)
        a = d.card
        title, sub = explanation(a)
        fill(im, 55, 244, 1810, 695, PANEL)
        fill(im, 55, 244, 8, 695, colors[1] if a.twin else gold)
        label(im, title, 107, 313, 48, white, 0, "BlackItalic", 1220)
        label(im, sub, 108, 374, 28, COLD, 0, "Bold", 1254)
        self.action(
            "C    " + ("Three coaches" if a.twin else "Try two clocks"),
            "c",
            (1427, 293, 381, 81),
            False,
            gold,
            28,
        )
        if a.twin:
            items = [
                (a.twin, "1     Change coach", colors[2]),
                ("12 s cue", "Lane 1    /    Normal", colors[0]),
                ("20 s cue", "Lane 2    /    Slower", colors[1]),
            ]
        else:
            items = [(v, f"{i + 1}     Change coach", colors[i]) for i, v in enumerate(a.field)]
        for i, (coach, sub, c) in enumerate(items):
            x = 108 + i * 575
            if not a.twin or i == 0:
                self.action("", str(i + 1), (x, 444, 549, 155), False, c)
            else:
                fill(im, x, 444, 549, 155, CARD)
                fill(im, x, 595, 549, 4, c)
            label(im, sub, x + 28, 489, 24, c)
            label(im, coach, x + 27, 548, 40, white, 0, "BlackItalic", 483)
        label(im, "TRAINING SEED", 109, 652, 21, QUIET)
        self.action("Prev", "left", (108, 682, 120, 65))
        label(im, str(a.seed), 300, 714, 31, white, 0.5)
        self.action("Next", "right", (374, 682, 122, 65))
        label(im, "CHECKPOINT", 547, 652, 21, QUIET)
        self.action(
            "U    " + ("Graduation   /   128" if a.unit == 128 else "Halfway   /   64"),
            "u",
            (547, 682, 372, 65),
        )
        label(im, f"COMMON START    /    {a.key}", 973, 652, 21, QUIET)
        self.action("R    Random", "r", (973, 682, 220, 65))
        self.action("D    Default", "d", (1207, 682, 220, 65))
        label(im, "HURDLES    /    CM", 1483, 652, 21, QUIET)
        for i, (_, h) in enumerate(layout("race", a.key)):
            pill(im, str(round(100 * h)), 1483 + 109 * i, 682, 96, 65, INK, gold, 30)
        line = (
            "Watch the fraction of time left in each lane."
            if a.twin
            else "Q    Switch lineups    /    1, 2, 3    Cycle coaches"
        )
        label(im, line, 108, 851, 27, white, 0, "Bold", 942)
        self.action("SPACE      Start the 24 m final", "space", (1114, 802, 694, 94), True, gold, 32)
        label(
            im,
            "24 m     /     3 solid hurdles     /     12 s limit     /     125 decisions per second",
            67,
            1005,
            24,
            COLD,
        )
        label(im, "F   Full screen        ESC   Exit", 1859, 1005, 23, QUIET, 1)

    def track(self, d):
        lanes = d.heat.lanes
        self.regions = []
        self.im = im = course(len(lanes)).copy()
        a = d.card
        paused = d.screen == "paused"
        state = d.paused if paused else d.screen
        mode = {"count": "READY", "score": "JUDGING", "live": "LIVE", "replay": "REPLAY"}[state]
        caption = ("PAUSED" if paused else mode) + ("    /    0.25x" if d.slow else "")
        label(im, caption, 764, 59, 36, MINT if state == "live" else gold)
        label(im, f"Seed  {a.seed}    /    Unit  {a.unit}", 1430, 43, 25, white, 1)
        label(im, f"Start  {a.key}", 1430, 78, 21, COLD, 1)
        digits(im, f"{d.ms / 1000:.3f} s", 1858, 58, 52, white, navy, 1)
        if state == "count":
            pill(im, str(max(1, ceil(d.timer))), 851, 153, 218, 160, navy, gold, 117)
        else:
            cue = (
                a.twin + "   /   Watch the time signal   /   Same 12 s limit"
                if a.twin
                else "24 m    /    Three legal jumps to finish    /    Heights in cm"
            )
            pill(im, cue, 505, 164, 910, 64, navy, white, 27)
        for i, (lane, b) in enumerate(zip(lanes, BASES[len(lanes)], strict=True)):
            tick = min(d.tick_id, lane.integrated)
            ended = lane.result is not None and lane.stop <= tick
            y = b - 135
            fill(im, 29, y, 271, 122, navy)
            fill(im, 29, y, 6, 122, colors[i])
            label(im, name(a, i), 55, y + 28, 27, colors[i], 0, "BlackItalic", 228)
            q = lane.poses[tick]
            digits(im, f"{q[0]:z.2f} m", 56, y + 65, 27)
            if ended:
                label(
                    im, outcome(lane.result), 55, y + 99, 20, MINT if lane.result["success"] else gold
                )
            elif a.twin:
                # The last action producing the visible pose used this fraction.
                u = max(0, (tick - 1) // 4)
                fraction = 1 - u / (lane.clock * 125)
                fill(im, 56, y + 94, 115, 9, STEEL)
                fill(im, 56, y + 94, round(115 * fraction), 9, colors[i])
                digits(im, f"{100 * fraction:.1f}%", 278, y + 97, 20, white, navy, 1)
            else:
                label(im, "Lane " + str(i + 1), 55, y + 99, 20, COLD)
            hits = {j for j, t in lane.body.contacts if t <= tick}
            if ended:
                hits.update(j for j, v in enumerate(lane.bars) if v["hit"] >= 0)
            if hits:
                # Signal solver contact even while the body obscures the bar.
                pill(im, "HIT", 211, y + 48, 79, 33, RED, INK, 18)
            x = (q[0] - LEFT) * M
            show_course(im, lane.body.bars, hits, LEFT, b, M, x)
            pose = centres(q[None])[0, :, ::-1, :]
            draw_body(im, "walk", pose, q[0], 0.0, x, b, M, colors[i], tick * 0.002)
        self.action("SPACE    " + ("Resume" if paused else "Pause"), "space", (36, 995, 303, 66))
        self.action("S    " + ("Normal speed" if d.slow else "Slow motion"), "s", (356, 995, 328, 66))
        if state == "replay":
            self.action("Left   /   -2 ms", "left", (741, 995, 249, 66))
            self.action("Right   /   +2 ms", "right", (1001, 995, 249, 66))
            label(im, "Review each step", 1411, 1028, 22, COLD, 0.5)
        else:
            detail = "Last time input    /    % remaining" if a.twin else "First legal finish wins"
            label(im, detail, 1124, 1028, 24, white, 0.5)
        self.action("ESC    Set up", "escape", (1599, 995, 286, 66))

    def board(self, d):
        im = self.banner(d)
        a = d.card
        fill(im, 55, 237, 1810, 689, PANEL)
        label(im, verdict(d), 106, 306, 57, gold, 0, "BlackItalic", 1113)
        info = (
            a.twin + "    /    " if a.twin else ""
        ) + f"{a.seed}    /    Unit {a.unit}    /    Start {a.key}"
        label(im, info, 1813, 309, 23, white, 1, "Black", 558)
        xs = (148, 591, 799, 1007, 1245, 1483, 1669)
        headers = [
            "TIME CUE" if a.twin else "COACH",
            *(f"{round(h * 100)} CM" for _, h in layout("race", a.key)),
            "POSITION",
            "STOP",
            "RULING",
        ]
        for i, x in enumerate(xs):
            label(im, headers[i], x, 414, 22, QUIET, 0 if i == 0 else 0.5)
        for i, lane in enumerate(d.heat.lanes):
            y = 489 + 105 * i
            r = lane.result
            fill(im, 106, y - 41, 1707, 84, CARD)
            fill(im, 106, y - 41, 6, 84, colors[i])
            label(im, name(a, i), xs[0], y, 34, colors[i], 0, "BlackItalic", 305)
            for j, bar in enumerate(lane.bars):
                title, c = tag(bar)
                label(im, title, xs[j + 1], y, 25, c, 0.5)
            label(im, f"{r['metres']:z.2f} m", xs[4], y, 26, white, 0.5)
            label(im, f"{r['stop'] * 0.002:.3f} s", xs[5], y, 26, white, 0.5)
            label(im, outcome(r), xs[6], y, 25, MINT if r["success"] else gold, 0.5, "Black", 210)
        if a.twin:
            label(
                im,
                "Same body, course and checkpoint. Only the clock input changed.",
                109,
                714,
                30,
                MINT,
            )
        label(
            im,
            "A legal jump needs a clean crossing, at least 80 ms in flight and a stable landing.",
            109,
            806,
            27,
            white,
            0,
            "Bold",
        )
        label(
            im,
            "Receipt saved    /    Decisions and poses can be verified"
            if d.saved
            else "Receipt unavailable",
            109,
            864,
            23,
            COLD,
        )
        for caption, k, x, w in (
            ("SPACE   Replay", "space", 56, 350),
            ("S   Slow replay", "s", 423, 323),
            ("R   Run again", "r", 763, 300),
            ("C   Switch mode", "c", 1080, 351),
            ("ESC   Set up", "escape", 1448, 415),
        ):
            self.action(caption, k, (x, 962, w, 76), k == "space", gold if k == "space" else None)
