"""Equal target practice, one lesson substitution, and the separate clock test."""

from statistics import mean

from academy.report_art import (
    NAMES,
    SKILLS,
    ARMS,
    TONE,
    L,
    R,
    WIDTH_IN,
    INK,
    NIGHT,
    WHITE,
    TEAL,
    WARM,
    VIOLET,
    SUB,
    ORANGE,
    BLUE,
    CLOUD,
    TINT,
    pp,
    pct,
)
from academy.report_results import interval, stripe
from academy.report_data import table, total, index


def dose(s, d, notes):
    s.start(
        6,
        "Secondary tests   /   Opportunity cost",
        "What did the lessons cost?",
        "Direct spent twice as long on the final event. Compare each prepared graduate with Direct at halfway. "
        "Then change just one eight-unit block of the Academy timetable.",
    )
    s.heading(162, "Equal time on the full event", "64 units of full hurdle practice each")
    x = [L + 7, 198, 278, 352, R - 7]
    s.header(190, x, ["Coach", "All units", "Passes", "Rate", "Gap vs Direct at unit 64"])
    base = int(d.r.tests("direct", 64).sum())
    for i, a in enumerate(ARMS):
        y = 211 + i * 18
        stripe(s, y, i)
        count = d.final[a]["legal"] if i else base
        diff = d.secondary["target_dose", a, "direct-64"] if i else None
        if diff:
            assert abs(diff["estimate"] - (count - base) / d.n) < 1e-8
        s.row(
            y,
            x,
            [
                NAMES[a],
                128 if i else 64,
                f"{count:,}",
                pct(count / d.n, 2),
                interval(diff, 2) if i else "Reference",
            ],
            color=[TONE[a], INK, INK, INK, INK],
        )
    s.lines(
        L,
        344,
        WIDTH_IN,
        "The same 1,536 starts count in each row. The prepared athletes had another 64 lesson units and reached a lower "
        "learning rate. All intervals here are descriptive paired 95% intervals in percentage points.",
        10.2,
        13.8,
        count=3,
    )
    s.lines(L, 389, WIDTH_IN, notes["dose"], 10.6, 14.1, TEAL, "bold", count=2)
    s.heading(450, "Eight units to spend", "Same weights through unit 28")
    s.lines(
        L,
        472,
        WIDTH_IN,
        "Academy practised vertical jumps. No vertical spent that time jumping while moving. "
        "Compare both at unit 36 on the same 24 starts per student. Positive gaps favour vertical practice.",
        10.6,
        14,
        count=2,
    )
    x = [L + 7, 196, 274, 459, R - 7]
    s.header(525, x, ["Test", "Academy", "No vertical", "Gap [95% interval]", "Seeds +/−"])
    for i, t in enumerate((*d.skills, "race")):
        y = 546 + i * 18
        stripe(s, y, i)
        diff = d.secondary[f"{t}-after-vertical", "academy-36", "no-up-36"]
        first, other = [d.rate(a, t, 36) for a in ("academy", "no-up")]
        assert abs(diff["estimate"] - (first - other)) < 1e-8
        s.row(
            y,
            x,
            [
                SKILLS[t],
                pct(first),
                pct(other),
                interval(diff, 1),
                f"{diff['positive']}/{diff['negative']}",
            ],
            color=[INK, TEAL, VIOLET, INK, INK],
        )
    s.call(678, 99, "A short-term skill trade-off", notes["swap"], WARM, TINT, count=4)
    s.end("Source   /   summary/secondary.csv and the unit 36, 64 and 128 exams")


def clock(s, d, notes):
    s.start(
        11,
        "Exploratory follow-up   /   Live demonstration",
        "Can a clock change a jump?",
        "Place the same graduate in two lanes with identical physics. Both have 12 seconds. "
        "Only the fraction of time left shown to the controller counts down at a different rate.",
    )
    all_rows = [r for r in table("clock/blocks") if r["arm"] == "all"]
    assert sorted(r["seed"] for r in all_rows) == d.r.seeds
    n = total(all_rows, "n")
    assert n == total(all_rows, "changed_at_second") == 2688
    effects = index([r for r in table("clock/effects") if r["arm"] == "all"], "metric")
    s.box(L, 153, WIDTH_IN, 146, NIGHT, 7)
    s.word(L + 15, 176, "OBSERVATION 17     /     TIME REMAINING", 9.6, WHITE, "blk")
    s.word(R - 15, 176, "One deadline at 12 s", 9.6, CLOUD, "bold", "r")
    left, right, high, low = L + 56, R - 159, 197, 271
    mid = (left + right) * 0.5
    for ratio in (0, 0.5, 1):
        pos = low - ratio * (low - high)
        s.rule(left, pos, right, pos, "#3C5977", 0.55)
        s.word(left - 8, pos + 3.1, f"{ratio:.1f}", 8.5, CLOUD, "bold", "r")
        s.word(left + (right - left) * ratio, 287, f"{ratio * 12:.0f} s", 9, CLOUD, "bold", "c")
    s.rule(mid, high, mid, low, CLOUD, 0.6, [3, 3])
    for j, (denominator, label, col) in enumerate(((12, "Normal", BLUE), (20, "Slower", ORANGE))):
        s.rule(left, high, right, high + (low - high) * 12 / denominator, col, 2.5)
        s.dot(mid, high + (low - high) * 6 / denominator, 3.2, col)
        s.word(right + 17, 207 + j * 38, label, 11, col, "blk")
        s.word(
            right + 17,
            222 + j * 38,
            f"1 − t/{denominator}    ·    {1 - 6 / denominator:.2f} at 6 s",
            9.4,
            WHITE,
            "bold",
        )
    s.lines(
        L,
        322,
        WIDTH_IN,
        f"The first motor commands matched in all {n:,} pairs. At 8 ms, the clock was the only differing input. "
        f"The average absolute change per clipped motor was {mean(r['mean_second_delta'] for r in all_rows):.6f}. "
        "The bodies could then reach a bar at different angles, speeds or times.",
        10.5,
        14.3,
        count=3,
    )
    s.heading(392, "What changed on 24 new starts?", "112 frozen graduates")
    x = [L + 7, 238, 310, 380, R - 7]
    s.header(419, x, ["Outcome", "Normal", "Slower", "Change", "95% interval"])
    for i, (k, label) in enumerate(
        (
            ("legal", "Legal finish"),
            ("prefix", "Clean prefix out of 3"),
            ("hit", "Hit a bar"),
            ("fall", "Fell"),
        )
    ):
        r = effects[k]
        y = 440 + 19 * i
        stripe(s, y, i)

        def signed(v, prefix=k == "prefix"):
            return f"{v:+.3f}" if prefix else pp(v, 2)

        values = [f"{r[j]:.3f}" if k == "prefix" else pct(r[j], 2) for j in ("normal", "slow")]
        s.row(
            y,
            x,
            [label, *values, signed(r["estimate"]), f"[{signed(r['lower'])}, {signed(r['upper'])}]"],
        )
    s.lines(
        L,
        524,
        WIDTH_IN,
        "Changes are slower minus normal in percentage points, except for the prefix in jumps. "
        "Intervals use the 16 training blocks and are descriptive. An early fall can prevent contact with a bar.",
        10.2,
        14.2,
        count=2,
    )
    s.heading(579, "One start, two verdicts", "All seven coaches pooled")
    for j, (tag, label) in enumerate(
        (
            ("normal_only", "Normal only"),
            ("slow_only", "Slower only"),
            ("both", "Both passed"),
            ("neither", "Both failed"),
        )
    ):
        x = L + 130 * j
        s.word(x, 610, f"{total(all_rows, tag):,}", 19.5, TEAL if j < 2 else VIOLET, "race")
        s.word(x, 627, label, 10.1, SUB, "bold")
    s.lines(L, 654, WIDTH_IN, notes["clock"], 10.55, 14, count=3)
    s.call(
        702,
        78,
        "Try the live experiment",
        "From extras/ run ./academy/play and press C. Pick a checkpoint, randomize the start with R, then press Space. "
        "Step through a crossing in the replay. For an offline demonstration, play The Second Clock.",
        count=3,
    )
    s.end(
        "Exploratory comparison   /   CLOCK.md and evidence/clock   /   Separate development starts"
    )
