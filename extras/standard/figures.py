"""Generate projector-size scientific figures only from the released tables."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DARK = "#081c36"
FROST = "#c4d6e6"
INK = "#f5fafb"
TEAL = "#58e1db"
GOLD = "#ffb966"
GRID = "#344c65"
HIGHLIGHT = "#9676e6"


def csvread(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def canvas(tag, title, subtitle):
    fig = plt.figure(figsize=(16, 9), facecolor=DARK, dpi=120)

    def text(x, y, s, size=14, color=INK, bold=False, **kw):
        fig.text(x, y, s, size=size, color=color, fontweight="bold" if bold else "normal", **kw)

    text(0.049, 0.932, "THE IMPOSSIBLE OLYMPICS     /     " + tag.upper(), 12, TEAL, True)
    text(0.049, 0.834, title, 32, INK, True)
    text(0.05, 0.779, subtitle, 15, FROST)
    return fig, text


def style(ax):
    ax.set_facecolor(DARK)
    ax.tick_params(colors=FROST, labelsize=13, length=0, pad=9)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_axisbelow(True)


def save(fig, dest):
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.open("xb") as f:
        fig.savefig(
            f, format="png", dpi=120, facecolor=DARK, metadata={"Software": "Olympic research team"}
        )
    plt.close(fig)


def selection(records, dest):
    body = json.loads((records / "recount.json").read_bytes())
    results = sorted((int(k), n) for k, n in body["archive"]["standard144"].items())
    assert len(results) == 16
    marks, passes = np.array(results).T
    budget = (8650752 + 4096 * marks) * 1e-6
    fig, label = canvas(
        "01     /     Checkpoint selection",
        "Which Spring raced?",
        "One training history on the same 144 development starts. Each point is a saved or reconstructed policy.",
    )
    ax = fig.add_axes([0.102, 0.209, 0.826, 0.465])
    style(ax)
    ax.set_xlim(8.48, 16.40)
    ax.set_ylim(-2, 106)
    ax.set_xticks([9, 10, 11, 12, 13, 14, 15, 16])
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.plot(budget, 100 * passes / 144, color=TEAL, linewidth=3, marker="o", ms=7)
    ax.set_xlabel(
        "Cumulative training decisions (millions), including inherited practice",
        fontsize=14,
        color=FROST,
        labelpad=13,
    )
    for m, tag, color, offset, align in [
        (960, "Academy budget", GOLD, (-12, -4), "right"),
        (1280, "Selected Early", INK, (-12, -1), "right"),
        (1792, "Mandatory last", GOLD, (0, -28), "right"),
    ]:
        index = np.where(marks == m)[0][0]
        x = budget[index]
        y = 100 * passes[index] / 144
        ax.scatter(x, y, s=150, color=color, zorder=3)
        ax.annotate(
            f"{tag}\n{passes[index]}/144   ·   {y:.1f}%",
            (x, y),
            xytext=offset,
            textcoords="offset points",
            color=color,
            weight="bold",
            size=14,
            va="center" if m != 1792 else "top",
            ha=align,
            bbox=dict(fc=DARK, ec="none", pad=2.6),
        )
    label(
        0.05,
        0.051,
        "Select on validation starts. Compare at a common budget on separate evaluation starts.",
        13,
        INK,
        True,
    )
    save(fig, dest / "selection.png")


def label_pp(v):
    return ("+" if v >= 0.05 else "") + f"{0.0 if abs(v)<.05 else v:.1f}".replace("-", "−")


def contrast(tag, title, subtitle, lines, foot, dest):
    fig, label = canvas(tag, title, subtitle)
    n = len(lines)
    split = 4
    h = 0.534
    top = 0.674
    ax = fig.add_axes([0.345, top - h, 0.415, h])
    style(ax)
    all_values = [abs(v) for _, _, values, avg, lo, hi in lines for v in (*values, lo, hi)]
    xmax = max(20, 20 * np.ceil(max(all_values) / 20))
    ax.set_xlim(-1.05 * xmax, 1.05 * xmax)
    ax.set_ylim(0, n)
    ticks = np.linspace(-xmax, xmax, 5)
    ax.set_xticks(ticks, [f"{i:+.0f}" if i else "0" for i in ticks])
    ax.set_yticks([])
    ax.grid(axis="x", color=GRID)
    ax.axvline(0, color=FROST, lw=1.3)
    for x, name in (
        (0.05, "FIRST MINUS SECOND"),
        (0.345, "DIFFERENCE IN PERCENTAGE POINTS"),
        (0.785, "MEAN      [INTERVAL]"),
    ):
        label(x, 0.704, name, 11, FROST, True)
    for i, (name, sub, points, avg, lo, hi) in enumerate(lines):
        assert abs(np.mean(points) - avg) < 0.00001 and lo <= hi
        color = TEAL if i < split else GOLD
        y = n - i - 0.5
        center = top - h * (i + 0.5) / n
        label(0.05, center + 0.003, name, 14, INK, True, va="bottom")
        label(0.05, center - 0.002, sub, 11.4, FROST, va="top")
        # A common vertical band per row protects the unit dots from the mean bar.
        ys = np.linspace(-0.02, 0.23, len(points))
        ax.scatter(points, y + ys, s=32, c=FROST, alpha=0.87, edgecolors="none", zorder=2)
        ax.hlines(y - 0.21, lo, hi, color=color, lw=3.4)
        ax.scatter(avg, y - 0.21, s=70, c=color, marker="D", edgecolors="none", zorder=4)
        label(0.785, center, label_pp(avg), 16, color, True, va="center")
        label(0.85, center, "[" + label_pp(lo) + ", " + label_pp(hi) + "]", 12, INK, False, va="center")
        if i == split - 1:
            ax.axhline(y - 0.5, color=GRID, lw=1.8)
    label(0.05, 0.036, foot, 12.3, FROST)
    save(fig, dest)


def study(memory, dest):
    b = memory / "study/summary"
    e = memory / "races/summary"
    m = csvread(e / "endpoints.csv")
    values = {(r["arm"], r["skill"], int(r["seed"])): 100 * float(r["success"]) for r in m}
    names = dict(
        plain="Plain",
        recent="Recent",
        review="Review",
        late="Late",
        direct="Direct",
        progressive="Progressive",
    )
    series = []
    for task, source in (("stand", b / "primary.csv"), ("race", e / "contrasts.csv")):
        for r in csvread(source):
            k = r["reference"]
            points = [values["coach", task, s] - values[k, task, s] for s in range(4101, 4117)]
            series.append(
                (
                    "Coach − " + names[k],
                    "Balance   ·   24 starts" if task == "stand" else "Hurdles   ·   96 starts",
                    points,
                    *(100 * float(r[z]) for z in ("estimate", "lower", "upper")),
                )
            )
    contrast(
        "02     /     Memory Coach",
        "Can a runner keep its balance?",
        "Final success at equal total practice. Dots show 16 paired seed differences. Diamonds show their average.",
        series,
        "Registered paired intervals cover 98.75% for balance and 97.5% for hurdles. Positive differences favor Coach.",
        dest / "memory.png",
    )


def recovery(tables, dest):
    tests = csvread(tables / "comparisons.csv")
    contrasts = csvread(tables / "head_to_head_by_unit.csv")
    series = []
    for group, prefix in (("single", "late-"), ("repeat", "")):
        for mode, name in (
            ("ppo", "PPO"),
            ("copy", "Copy"),
            ("anchor", "ordinary KL"),
            ("early", "rollback"),
        ):
            key = group + "/" + prefix + "ppd-" + ("" if mode == "early" else prefix) + mode
            (r,) = [
                v
                for v in tests
                if v["contrast"] == key and v["panel"] == "mean" and v["metric"] == "pass_pp"
            ]
            scores = [float(v["difference_pp"]) for v in contrasts if v["contrast"] == key]
            assert len(scores) == (8 if group == "single" else 6)
            series.append(
                (
                    "PPD − " + name,
                    (
                        "Original   ·   8 practice seeds"
                        if group == "single"
                        else "Recipe   ·   6 independent careers"
                    ),
                    scores,
                    *(float(r[z]) for z in ("effect", "low", "high")),
                )
            )
    contrast(
        "03     /     Replication",
        "Can Spring repeat the comeback?",
        "Legal finishes across three courses. Each lower dot averages four practice seeds within one new career.",
        series,
        "Diamonds show paired means. Lines show descriptive 95% intervals over paired units and starts. Positive differences favor PPD.",
        dest / "recovery.png",
    )


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--records", type=Path)
    p.add_argument("--tables", type=Path)
    p.add_argument("--memory", type=Path)
    a = p.parse_args()
    assert a.records or a.tables or a.memory
    if a.records:
        selection(a.records, a.folder)
    if a.memory:
        study(a.memory, a.folder)
    if a.tables:
        recovery(a.tables, a.folder)
