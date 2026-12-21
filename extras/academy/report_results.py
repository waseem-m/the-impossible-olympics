"""Graduation, retention and transfer figures drawn from the recorded denominators."""

from statistics import mean
import numpy as np

from academy.report_art import (
    Sheet,
    NAMES,
    SKILLS,
    TONE,
    ARMS,
    L,
    R,
    WIDTH_IN,
    WHITE,
    PAPER,
    TINT,
    TEAL,
    ORANGE,
    WARM,
    SUB,
    RULE,
    NIGHT,
    INK,
    BLUE,
    VIOLET,
    pp,
    pct,
    nice,
)
from academy.analysis import FAMILY
from academy.report_data import Data


def stripe(s, y, i):
    if i % 2 == 0:
        s.box(L, y - 13, WIDTH_IN, 18, PAPER)


def decimals(v, places=2):
    return "-" if v is None else f"{v:.{places}f}"


def interval(v, d=1):
    return f"{pp(v['estimate'], d)} [{pp(v['lower'], d)}, {pp(v['upper'], d)}]"


def primary(s: Sheet, d: Data, notes):
    s.start(
        4,
        "Primary test   /   Equal total practice",
        "Who cleared all three hurdles?",
        "The frozen final checkpoint faces the same 96 starts in each training block. "
        "Every order of the three bar heights appears 16 times. All falls count.",
    )
    s.heading(162, "Final 24 m exam", "1,536 starts per coach")
    x = [L + 7, 206, 259, 318, 380, 430, 484, R - 7]
    s.header(190, x, ["Coach", "Passes", "Rate", "Seeds", "Prefix", "Hit", "Fell", "Legal s"])
    for i, a in enumerate(ARMS):
        r = d.final[a]
        y = 210 + 18 * i
        stripe(s, y, i)
        s.row(
            y,
            x,
            [
                NAMES[a],
                f"{r['legal']:,}",
                pct(r["estimate"]),
                f"{r['seeds_legal']}/16",
                decimals(r["prefix"]),
                pct(r["hit"], 0),
                pct(r["fell"], 0),
                decimals(d.clean(a)),
            ],
        )
    s.lines(
        L,
        344,
        WIDTH_IN,
        "Seeds shows how many students finished legally at least once. Prefix counts consecutive valid jumps "
        "from bar one. Hits and falls may overlap. Mean time includes legal finishes only.",
        10,
        13.6,
        count=2,
    )
    s.heading(395, "Paired differences from Direct", "Percentage points   /   16 seed pairs")
    span = nice(
        max(
            abs(float(v))
            for a in FAMILY
            for v in [*d.changes[a], d.results[a]["lower"], d.results[a]["upper"]]
        )
        * 100,
        10,
    )
    x0, x1 = 137, 339
    pos = lambda v: (x0 + x1) / 2 + v * 100 * (x1 - x0) / (2 * span)
    for a in (-span, -span / 2, 0, span / 2, span):
        u = pos(a / 100)
        s.word(u, 417, f"{a:+.0f}" if a else "0", 8.3, SUB, "bold", "c")
        s.rule(u, 424, u, 559, SUB if a == 0 else RULE, 1 if a == 0 else 0.5)
    s.word(353, 417, "Mean [98.75% interval]", 8.8, SUB, "blk")
    s.word(R - 3, 417, "+/−", 8.8, SUB, "blk", "r")
    for i, a in enumerate(FAMILY):
        line = d.results[a]
        y = 440 + i * 35
        col = TONE[a]
        s.word(L, y + 4, NAMES[a], 10.3, col, "blk")
        for j, v in enumerate(d.changes[a]):
            s.dot(pos(v), y - 11 + j * 1.38, 1.45, "#859FBB")
        s.rule(pos(line["lower"]), y, pos(line["upper"]), y, col, 2.6)
        for k in ("lower", "upper"):
            u = pos(line[k])
            s.rule(u, y - 4, u, y + 4, col, 1.2)
        s.dot(pos(line["estimate"]), y, 5, WHITE)
        s.dot(pos(line["estimate"]), y, 3.65, col)
        s.word(353, y + 4, interval(line), 10.35, INK, "bold", limit=151)
        s.word(R - 3, y + 4, f"{line['positive']}/{line['negative']}", 10, SUB, "bold", "r")
    s.lines(
        L,
        581,
        WIDTH_IN,
        "Small dots show the individual seed differences. Signs count better and worse seeds. Ties are omitted from the two sign counts. "
        "Student intervals use a Bonferroni correction over four prespecified comparisons.",
        10,
        13.5,
        count=2,
    )
    s.word(L, 625, "Two sensitivity checks", 11.6, INK, "blk")
    for i, a in enumerate(FAMILY):
        j = i % 2
        row = d.results[a]
        x = L + 264 * j
        p = f"{row['holm']:.3f}" if row["holm"] >= 0.001 else "<0.001"
        s.word(x, 645 + 17 * (i // 2), NAMES[a], 9.5, TONE[a], "blk")
        text = f"[{pp(row['cross_lower'])}, {pp(row['cross_upper'])}]     Holm p {p}"
        s.word(x + 74, 645 + 17 * (i // 2), text, 9.5, INK, "bold", limit=173)
    s.lines(
        L,
        686,
        WIDTH_IN,
        "98.75% intervals use 16,000 resamples of seeds and starts within height order. The sign-flip test assumes "
        "symmetric paired differences and uses all 65,536 assignments with Holm correction.",
        10,
        13.5,
        count=2,
    )
    s.call(716, 64, "Decision rule", notes["primary"], count=2)
    s.end(
        "Source   /   summary/final.csv and primary.csv   /   Positive differences favour the named coach"
    )


def spark(s, x, y, w, h, series, top, color):
    dy = lambda a: y + h - h * a / top
    for v in (0, top / 2, top):
        s.rule(x, dy(v), x + w, dy(v), RULE, 0.65)
    s.rule(x + w * 0.5, y, x + w * 0.5, y + h, RULE, 0.7, [2, 2])
    points = [(x + w * i / (len(series) - 1), dy(float(v))) for i, v in enumerate(series)]
    for (u, v), (U, V) in zip(points, points[1:], strict=False):
        s.rule(u, v, U, V, color, 1.9)
    for u, v in points:
        s.dot(u, v, 1.25, color)
    s.dot(*points[-1], 2.8, color)


def racing(s, d, notes):
    s.start(
        5,
        "Secondary tests   /   Progress and competition",
        "Did early progress turn into wins?",
        "A student can learn the first obstacle without stringing three jumps together. "
        "A fast survivor can also look impressive while its classmates fail.",
    )
    s.heading(161, "How pass rates evolved", "Same 24 starts every eight units")
    paths = {k: d.path(k) for k in ARMS[:5]}
    hi = nice(100 * max(np.max(y) for y in paths.values()), 10)
    for j, (a, y) in enumerate(paths.items()):
        x = L + 104 * j
        s.word(x, 188, NAMES[a], 10.6, TONE[a], "blk", limit=91)
        spark(s, x + 1, 199, 89, 55, y, hi / 100, TONE[a])
        s.word(x, 271, f"{pct(d.final[a]['area'])} area", 9.7, INK, "bold")
        count = sum(x["quarter"] is not None for x in d.curves[a, "race"])
        s.word(x, 287, f"{count}/16 sustained", 9.1, SUB, "bold", limit=97)
    s.lines(
        L,
        308,
        WIDTH_IN,
        f"Mean curves span units 0–128 and 0–{hi:.0f}% legal. Dashes mark halfway. Area averages success over training. "
        "Sustained counts students passing at least 25% on two successive tests.",
        10,
        13.4,
        count=2,
    )
    s.heading(
        363, "Head to head against Direct", "Same seed, same start   /   Earlier legal finish wins"
    )
    x = [L + 7, 172, 224, 269, 343, 417, 485, R - 7]
    s.header(
        389, x, ["Coach", "Wins", "Losses", "Ties", "Both fail", "Both pass", "Time gap", "By 8 s"]
    )
    for i, a in enumerate(ARMS[1:]):
        r = d.pairs(a)
        y = 410 + i * 18.4
        stripe(s, y, i)
        delta = "-" if r["time"] is None else f"{r['time']:+.2f}"
        s.row(
            y,
            x,
            [
                NAMES[a],
                r["win"],
                r["loss"],
                r["tie"],
                r["both_out"],
                r["both_valid"],
                delta,
                pct(d.final[a]["by_8s"]),
            ],
        )
    s.lines(
        L,
        526,
        WIDTH_IN,
        "Wins include legal finishes against failures. Both fail gives no medal. A negative gap means the coach was faster "
        "in seconds when both finished legally. By 8 s counts legal arrivals across all starts.",
        10,
        13.6,
        count=2,
    )
    s.heading(578, "Can graduates handle a new course?", "48 other shared starts per seed")
    x = [L + 7, 198, 301, 399, R - 7]
    s.header(604, x, ["Coach", "Shifted", "Seven bars", "40 m flat", "16 m with gait"])
    for i, a in enumerate(ARMS[:5]):
        y = 624 + 17.5 * i
        stripe(s, y, i)
        gait = (
            (d.r.tests(a, skill="run", field="leads") >= 6)
            & (d.r.tests(a, skill="run", field="late") >= 1)
            & (d.r.tests(a, skill="run") == 1)
        ).mean()
        s.row(
            y,
            x,
            [
                NAMES[a],
                pct(d.rate(a, "tour")),
                pct(d.rate(a, "long")),
                pct(d.rate(a, "endure")),
                pct(gait),
            ],
        )
    s.lines(
        L,
        717,
        WIDTH_IN,
        "Shifted moves two bars and adds 3 cm. The seven-bar limit is 80 m in 30 s. Flat travel needs 40 m in 20 s. "
        "The last column uses the original 24 starts, requiring six changes of leading support including one in the final quarter.",
        10,
        13.4,
        count=3,
    )
    s.word(L, 775, notes["travel"], 10.5, TEAL, "blk", limit=WIDTH_IN)
    s.end("Secondary analyses   /   A dash means there was no mutually legal race to time")


def shade(v):
    return (
        "#"
        + bytes(
            round(a + (b - a) * v) for a, b in zip((235, 245, 248), (1, 87, 109), strict=True)
        ).hex()
    )


def retention(s, d, notes):
    s.start(
        7,
        "Secondary tests   /   Retention",
        "Which lessons survived graduation?",
        "Re-test each frozen policy on the same tasks and reset keys. "
        "A low final score can mean either a failure to learn or a loss after earlier success.",
    )
    s.heading(162, "Final pass rates", "Each skill uses 16 students × 24 starts")
    for k, t in enumerate((*d.skills, "average")):
        s.word(161 + k * 60.5, 190, SKILLS.get(t, "Mean"), 9.6, INK, "blk", "c")
    for i, a in enumerate(ARMS):
        y = 197 + 24 * i
        s.word(L, y + 15, NAMES[a], 10.4, TONE[a], "blk")
        for j, v in enumerate([*(d.rate(a, t) for t in d.skills), d.breadth(a)]):
            x = 132 + j * 60.5
            s.box(x, y, 58, 21, shade(v) if j < 6 else NIGHT, 2)
            s.word(
                x + 29, y + 14.6, pct(v), 9.8, WHITE if j == 6 or v > 0.58 else INK, "bold", "c", 55
            )
    s.lines(
        L,
        385,
        WIDTH_IN,
        "Balance, recovery after a push and the vertical jump require a steady finish near home. Run needs 16 m in "
        "8 s. Moving jumps use markers without collision boxes. Low bars are solid. Darker cells mean higher pass rates.",
        10,
        13.7,
        count=3,
    )
    s.heading(448, "Loss after acquisition", "Students meeting each criterion")
    x = [L + 7, 186, 251, 322, 406, 470, R - 7]
    s.header(
        476,
        x,
        ["Skill", "Block end", "Final", "Lost / learnt", "Early block", "Final", "Lost / learnt"],
    )
    for i, t in enumerate(d.skills):
        y = 497 + 18 * i
        stripe(s, y, i)
        vals = []
        for a in ("academy", "revisit"):
            k, l, u = d.loss(a, t)
            vals.extend([pct(u), pct(d.rate(a, t)), f"{l}/{k}" if k else "-"])
        s.row(
            y, x, [SKILLS[t], *vals], color=[INK] + [TEAL] * 3 + [VIOLET] * 3, face="bold", size=10.3
        )
    s.lines(
        L,
        612,
        WIDTH_IN,
        "Teal shows Academy at lesson end and graduation. Purple shows Refreshers after the initial three-quarter block and "
        "at graduation. Mastery requires at least 18 of 24 passes. Loss requires a drop of at least 12 passes to six or fewer. "
        "The denominator contains only students who acquired the skill.",
        10,
        13.7,
        count=4,
    )
    s.lines(L, 679, WIDTH_IN, notes["sustained"], 10.5, 14.3, count=2)
    s.call(716, 65, "Behavioural evidence", notes["retention"], count=2)
    s.end("Sources   /   summary/retention.csv, curves.csv, refreshers.csv and cells.csv")


def commands(s, d, notes):
    s.start(
        8,
        "Mechanism   /   Paired command test",
        "Red light, green light",
        "Take the same body, start and checkpoint. Run two three-second trials on empty ground. "
        "At reset the only input that changes is whether the runner should stay at home.",
    )
    s.box(L, 151, WIDTH_IN, 100, NIGHT, 7)
    for j, (color, label, rule) in enumerate(
        (
            (
                ORANGE,
                "RED   /   STAY",
                "Stay upright. Finish within 60 cm of home, nearly still and with little tilt for the last 0.4 s.",
            ),
            (
                BLUE,
                "GREEN   /   GO",
                "Stay upright through the bell and finish at least six metres ahead. The short clock is the same in both lanes.",
            ),
        )
    ):
        x = L + 19 + 250 * j
        s.dot(x + 3, 174, 5, color)
        s.word(x + 16, 178, label, 11.2, color, "blk")
        s.lines(x, 201, 215, rule, 10.5, 14, WHITE, count=3)
    s.heading(287, "The same Academy students as they learn", "384 paired starts per age")
    x = [L + 7, 185, 243, 304, 354, 415, 483, R - 7]
    s.header(313, x, ["Last lesson", "Unit", "Red", "Green", "Both", "Left", "Fell", "Move"])
    for i, (age, lesson) in enumerate(
        ((4, "Balance"), (12, "Recovery"), (28, "Running"), (128, "Graduation"))
    ):
        y = 334 + 20 * i
        stripe(s, y, i)
        vals = [
            pct(d.command("academy", age, f)) for f in ("red", "green", "both", "left", "red_fall")
        ]
        s.row(y, x, [lesson, age, *vals, f"{d.command('academy', age, 'movement'):+.2f} m"])
    s.lines(
        L,
        423,
        WIDTH_IN,
        "Both counts pairs passing both commands. Left means the red athlete stayed upright but was outside the zone "
        "at some point in the final 0.4 s. Fell also refers to red. Move is mean green minus red displacement, "
        "with falls held at the stopping pose.",
        10,
        13.7,
        count=3,
    )
    s.heading(478, "Can graduates tell the commands apart?", "24 matched starts per seed")
    x = [L + 7, 200, 261, 326, 395, 471, R - 7]
    s.header(504, x, ["Coach", "Red", "Green", "Both", "Red fall", "Green fall", "Action gap"])
    for i, a in enumerate(ARMS):
        y = 525 + i * 18
        stripe(s, y, i)
        vals = [pct(d.command(a, 128, k)) for k in ("red", "green", "both", "red_fall", "green_fall")]
        s.row(y, x, [NAMES[a], *vals, decimals(d.command(a, 128, "change"), 3)])
    s.lines(
        L,
        660,
        WIDTH_IN,
        "The action gap averages absolute differences across six clipped first commands, on a 0–2 scale. "
        "All 32 Direct and Progressive graduates retained their random input weights for the stay cue. "
        "They reacted to it without ever practising it. A reaction alone cannot establish learning.",
        10.2,
        14,
        count=3,
    )
    s.call(716, 64, "What changed after running practice?", notes["signal"], count=2)
    s.end("Source   /   signals/starts.csv and effects.csv   /   10,752 red-green pairs")


def transfer(s, d, notes):
    s.start(
        9,
        "Secondary tests   /   Controlled restarts",
        "What transfers with the actor?",
        "Keep only the network that produces the six action means. Reset the value function, optimizer "
        "and exploration. Pair reset streams and initial action noise within a seed.",
    )
    s.heading(163, "Starting the full event", "Additional race training   /   Pass rates")
    s.lines(
        L,
        185,
        WIDTH_IN,
        "At halfway, three coaches have taught 6.29 million decisions of preparation. Fresh starts at the same "
        "random actor as the seed's original Direct. Give all four an additional 1,572,864 race decisions. "
        "Test 48 starts per seed at four fixed points.",
        10.6,
        14.6,
        count=3,
    )
    for k, (task, headings, steps, arms, cols) in enumerate(
        [
            (
                "race",
                ["Previous coach", "0", "0.52 M", "1.05 M", "1.57 M", "Area", "Area vs fresh"],
                [0, 16, 32, 48],
                ("fresh", "ramp", "academy", "no-up"),
                [L + 7, 171, 236, 303, 365, 418, R - 7],
            ),
            (
                "stand",
                ["Previous coach", "0", "33 k", "66 k", "131 k", "262 k", "Area", "Area vs fresh"],
                [0, 1, 2, 4, 8],
                ("fresh", "direct", "academy"),
                [L + 7, 160, 211, 262, 313, 364, 417, R - 7],
            ),
        ]
    ):
        start = 249 if not k else 477
        s.header(start, cols, headings)
        for i, a in enumerate(arms):
            y = start + 21 + i * 19.5
            stripe(s, y, i)
            group = arms[1] if a == "fresh" else a
            series = [d.probe(task, group, u) for u in (*steps, "area")]
            index = "baseline" if a == "fresh" else "value"
            values = [pct(r[index]) for r in series]
            diff = "Reference" if a == "fresh" else interval(series[-1], 2)
            s.row(y, cols, [NAMES.get(a, "Fresh"), *values, diff], size=9.6)
    s.lines(L, 356, WIDTH_IN, notes["newrace"], 10.5, 14.4, count=3)
    s.heading(409, "Learning to stand again", "Additional balance training   /   Pass rates")
    s.lines(
        L,
        431,
        WIDTH_IN,
        "Transfer fully trained Direct and Academy means after 12.58 million decisions. Give both graduates and a fresh actor "
        "262,144 new balance decisions. Test 24 starts per seed. Include every student regardless of past mastery.",
        10.5,
        14.3,
        count=3,
    )
    s.lines(
        L,
        559,
        WIDTH_IN,
        "Area averages each learning curve across the added practice budget by the trapezoidal rule. "
        "Rightmost columns show paired differences from Fresh in percentage points with descriptive 95% intervals. "
        "The common initial spread is 0.35 and the new learning rate stays at 0.00022.",
        10.2,
        13.8,
        count=3,
    )
    s.lines(L, 619, WIDTH_IN, notes["relearn"], 10.5, 14.3, count=3)
    s.call(
        681,
        98,
        "What counts as negative transfer?",
        "A lower area than Fresh means the transferred starting point did worse during that amount of new practice. "
        "A faster return to balance can reflect a general body-control advantage. A failed jump alone cannot show "
        "negative transfer. These controls all cost extra decisions and never replace a primary actor.",
        WARM,
        TINT,
        count=4,
    )
    s.end(
        "Source   /   transfer/actors.csv, results.csv and contrasts.csv   /   112 separate branches"
    )


def robustness(s, d, notes):
    s.start(
        10,
        "Sensitivity   /   Audit",
        "Could the learning rate change the story?",
        "Direct did better at the higher pilot rate. Repeat all seven schedules at that rate for the first four "
        "seeds. Keep the same resets, practice, taper and checkpoint rule.",
    )
    s.heading(166, "The same four blocks at both rates", "384 starts per coach and rate")
    x = [L + 7, 187, 252, 323, 409, 474, R - 7]
    s.header(191, x, ["Coach", "Main", "Higher", "Change", "Gap shift", "Prefix A", "Prefix B"])
    for i, a in enumerate(ARMS):
        y = 212 + i * 18
        stripe(s, y, i)
        legal = d.alternate[a, "legal"]
        prefix = d.alternate[a, "prefix"]
        line = [pct(mean(v[k] for v in legal)) for k in ("common", "other")]
        move = [pp(mean(v[k] for v in legal)) for k in ("change", "difference_of_differences")]
        px = [decimals(mean(v[k] for v in prefix)) for k in ("common", "other")]
        s.row(y, x, [NAMES[a], *line, *move, *px])
    s.lines(
        L,
        348,
        WIDTH_IN,
        "Main (A) starts at 0.00022 and Higher (B) at 0.00034. Change is B minus A in percentage points. "
        "Gap shift subtracts Direct's own change. Prefix counts consecutive clean jumps out of three. "
        "These four blocks are a sensitivity check and stay separate from the primary inference.",
        10,
        13.7,
        count=3,
    )
    s.call(400, 66, "How much does that matter?", notes["rates"], WARM, TINT, count=2)
    s.heading(497, "Training budget", "One decision commands all six motors")
    x = [L + 7, 296, 389, R - 7]
    s.header(522, x, ["Stage", "Fits", "Per fit", "Total decisions"])
    for j, (label, m, u, n) in enumerate(
        zip(
            [
                "Feasibility and pilots",
                "Primary comparison",
                "Alternate rate",
                "Actor restarts",
                "Interrupted prefix",
            ],
            ["48", "112", "28", "112", "16 partial"],
            ["Varies", "12,582,912", "12,582,912", "Varies", "Logged only"],
            d.exposure(),
            strict=True,
        )
    ):
        y = 543 + j * 18.5
        stripe(s, y, j)
        s.row(y, x, [label, m, u, f"{n:,}"])
    stats = d.timings["combined"]
    s.lines(
        L,
        643,
        WIDTH_IN,
        f"Primary and alternate fits spanned {stats['wall_s'] / 3600:.2f} h from first start to last finish. "
        f"Up to {stats['peak_1s']} ran together for a full second. They averaged {stats['decisions_s']:,.0f} decisions/s combined. "
        "This includes time between fits and excludes separate pilot and transfer jobs.",
        10.4,
        14.1,
        count=3,
    )
    s.lines(
        L,
        696,
        WIDTH_IN,
        "The interrupted work was archived. A fresh launch matched all 4,848 logged updates except elapsed time "
        "and all 48 saved policy files byte for byte. Unflushed work is unknown. The interrupted rows add no independent evidence.",
        10.4,
        14.1,
        count=3,
    )
    s.lines(L, 751, WIDTH_IN, notes["audit"], 10.5, 14, TEAL, "bold", count=3)
    s.end("Sources   /   rate-test/paired.csv, workload.json and umpire/graduation.csv")
