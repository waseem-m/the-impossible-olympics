"""Verify the corrected Spring experiments, Vault control and Figure 7 diagnostic."""

import gzip
import json
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import permutations

from evidence_io import EVIDENCE, ROOT, read_rows, require

SEEDS = (74111, 74112, 74113)
ARMS = ("ordinary", "randomized", "adversarial")
HEIGHTS = tuple(permutations((12, 22, 32)))
# Spring panel keys and challenge keys occupy disjoint ranges.
STARTS = set(range(2131400000, 2131400096))
CHALLENGE = set(range(2131401000, 2131401096))


def outcome(value):
    require(value in ("0", "1", 0, 1), f"Invalid legal-finish flag {value!r}")
    return int(value)


def sensitivity(name, panels, expected):
    """Compare sets of successful starts, since unchanged totals can hide reversals."""
    ordinary = panels["ordinary"]
    print(f"  {name} ordinary {len(ordinary)}/96")
    for panel, reference in expected.items():
        changed = panels[panel]
        counts = len(changed), len(ordinary - changed), len(changed - ordinary)
        require(counts == reference, f"{name} {panel} finishes/lost/gained changed: {counts}")
        print(f"    {panel} {counts[0]}/96   lost {counts[1]}, gained {counts[2]}")


def vault():
    """The Cat control comes from the original Tier 1 panel."""
    packet = ROOT / "extras/tier1/evidence/scores/cat-living.json.gz"
    with gzip.open(packet, "rt", encoding="utf-8") as source:
        (parent,) = (r for r in json.load(source)["records"] if r["arm"] == "parent")
    starts = {}
    panels = {"ordinary": {}, "height": {}}
    for row in parent["rows"]:
        if row["panel"] in panels:
            panel, key = panels[row["panel"]], row["key"]
            require(key not in panel, f"Duplicate Vault start {key}")
            require(starts.setdefault(key, row["start"]) == row["start"], f"Vault start {key}")
            panel[key] = outcome(row["legal"])
    require(
        all(set(p) == set(range(6410000, 6410096)) for p in panels.values()), "Incomplete Vault panel"
    )
    wins = {name: {k for k, passed in p.items() if passed} for name, p in panels.items()}
    require(len(wins["ordinary"]) == 62, "Vault ordinary count changed")
    sensitivity("Vault", wins, {"height": (62, 23, 23)})


def challenge(rows):
    """Test three selectors against one frozen Spring and the same 96 approaches."""
    rows = list(rows)
    results = {}
    columns = (
        {"key"}
        | {f"pass_{i}" for i in range(6)}
        | {f"{role}_{seed}" for role in ("fixed", "learned") for seed in SEEDS}
    )
    for row in rows:
        require(row.keys() == columns, "Incorrect Spring selector seeds or case columns")
        key = int(row["key"])
        require(key not in results, f"Duplicate selector test {key}")
        results[key] = tuple(outcome(row[f"pass_{j}"]) for j in range(6))
    require(set(results) == CHALLENGE, "Incomplete Spring challenge")
    totals = tuple(map(sum, zip(*results.values())))
    fixed = learned = 0
    expected = Fraction(0)
    for seed in SEEDS:
        choices = [int(r[f"learned_{seed}"]) for r in rows]
        require(all(0 <= j < 6 for j in choices), f"Invalid order for selector {seed}")
        control = {int(r[f"fixed_{seed}"]) for r in rows}
        require(control == {3}, f"Incorrect fixed order for selector {seed}")
        fixed += totals[next(iter(control))]
        learned += sum(results[int(r["key"])][j] for r, j in zip(rows, choices))
        # Reassign the same multiset of choices uniformly among starts within each fit.
        # For each order, its expected contribution is frequency × observed pass rate.
        expected += sum(Fraction(count * totals[j], len(rows)) for j, count in Counter(choices).items())
    require(
        (fixed, expected, learned) == (123, Fraction(1547, 16), 63), "Spring challenge outcomes changed"
    )
    print(
        f"  Spring finishes / 288   fixed {fixed}, reassigned expectation "
        f"{float(expected):.4f}, learned {learned}"
    )


def practice(rows):
    """Count completed training episodes, independently of evaluation wins."""
    seen = set()
    histograms = defaultdict(Counter)
    for row in rows:
        seed, arm, key = int(row["seed"]), row["practice"], int(row["key"])
        order = int(row["order"])
        require(
            seed in SEEDS and arm in ARMS[1:] and 0 <= order < 6,
            "Invalid Spring practice seed, schedule or height order",
        )
        require((seed, arm, key) not in seen, f"Duplicate {arm} episode {seed}/{key}")
        seen.add((seed, arm, key))
        histograms[arm][order] += 1
    require(
        {(s, a) for s, a, _ in seen} == {(s, a) for s in SEEDS for a in ARMS[1:]},
        "Missing Spring practice cohort",
    )
    for arm, reference in (
        ("randomized", [51, 61, 61, 62, 62, 50]),
        ("adversarial", [199, 0, 64, 46, 13, 15]),
    ):
        counts = [histograms[arm][j] for j in range(6)]
        require(counts == reference, f"{arm} practice orders changed")
        print(
            f"  {arm} practice   ascending heights in {counts[0]}/{sum(counts)} episodes"
            f"   all orders {counts}"
        )


def spring(rows):
    """Table 6. Each row joins the parent and all nine students on one start."""
    panels = {name: {} for name in ("ordinary", "height", "spacing")}
    starts = {}
    columns = {"panel", "key", "start", "middle_m", "h1_cm", "h2_cm", "h3_cm", "parent"}
    columns.update(f"{seed}-{arm}" for seed in SEEDS for arm in ARMS)
    for row in rows:
        require(row.keys() == columns, "Incorrect Spring training seeds or case columns")
        name, key = row["panel"], int(row["key"])
        require(name in panels and key not in panels[name], f"Invalid or duplicate {name}/{key}")
        require(
            row["start"] and starts.setdefault(key, row["start"]) == row["start"],
            f"Unmatched Spring start {key}",
        )
        middle = (13.5 if key % 2 else 12.5) if name == "spacing" else 13.0
        heights = tuple(int(row[f"h{i}_cm"]) for i in (1, 2, 3))
        target = tuple(h + 2 * (name == "height") for h in HEIGHTS[key % 6])
        require(
            float(row["middle_m"]) == middle and heights == target,
            f"Incorrect Spring layout {name}/{key}",
        )
        panels[name][key] = row
    require(all(set(p) == STARTS for p in panels.values()), "Incomplete Spring panels")
    wins = {name: {k for k, r in p.items() if outcome(r["parent"])} for name, p in panels.items()}
    require(len(wins["ordinary"]) == 87, "Spring ordinary count changed")
    sensitivity("Spring", wins, {"height": (87, 6, 6), "spacing": (62, 29, 4)})

    # The two partitions differ in reset keys AND height orders. No causal spacing estimate.
    for position in ("13.5", "12.5"):
        panels[position] = {
            k: r for k, r in panels["spacing"].items() if float(r["middle_m"]) == float(position)
        }
    print("  Table 6 | student finishes   ordinary, uniform, adversarial practice")
    for name, reference in (
        ("ordinary", (254, 280, 241)),
        ("height", (257, 278, 251)),
        ("spacing", (175, 189, 171)),
        ("13.5", (63, 55, 79)),
        ("12.5", (112, 134, 92)),
    ):
        cases = panels[name].values()
        scores = [
            [sum(outcome(row[f"{seed}-{arm}"]) for row in cases) for seed in SEEDS] for arm in ARMS
        ]
        totals = tuple(map(sum, scores))
        require(totals == reference, f"Spring student finishes changed on {name}: {totals}")
        if name in ("13.5", "12.5"):
            shifts = tuple(a - u for a, u in zip(scores[2], scores[1]))
            expected = (19, 13, -8) if name == "13.5" else (-16, -20, -6)
            require(shifts == expected, f"Changed paired practice differences at {name}")
        print(f"    {name:8} {totals} / {len(cases) * len(SEEDS)}")
    print("    Position split is exploratory. Different starts and height orders.")


def spacing(rows):
    """Figure 7 holds each initial state and height order fixed across positions."""
    reference = {
        11.75: (24, 5),
        11.875: (22, 2),
        12: (21, 1),
        12.25: (20, 9),
        12.5: (24, 22),
        13: (24, 17),
        13.5: (4, 17),
        13.75: (24, 21),
        14: (24, 20),
        14.125: (24, 18),
        14.25: (23, 8),
    }
    panels = defaultdict(dict)
    starts = {}
    for row in rows:
        key, position = int(row["key"]), float(row["middle_m"])
        require(
            position in reference and key not in panels[position],
            f"Invalid or duplicate spacing case {position}/{key}",
        )
        require(
            row["start"] and starts.setdefault(key, row["start"]) == row["start"],
            f"Unmatched spacing start {key}",
        )
        require(
            row["physics_living"] and row["physics_living"] == row["physics_fast"],
            f"Unmatched physics at {position}/{key}",
        )
        heights = tuple(map(int, row["heights_cm"].split("/")))
        require(
            row["distance"] == "24" and heights == HEIGHTS[(key - 1908000000) % 6],
            f"Incorrect spacing layout at {position}/{key}",
        )
        panels[position][key] = outcome(row["Living"]), outcome(row["Fast"])
    series = []
    for position, expected in reference.items():
        require(
            set(panels[position]) == set(range(1908000000, 1908000024)),
            f"Incomplete spacing grid at {position}",
        )
        counts = tuple(map(sum, zip(*panels[position].values())))
        require(counts == expected, f"Figure 7 finishes changed at {position}")
        series.append(counts)
    print("Figure 7 | matched starts by middle hurdle position")
    print("  Metres      ", *(f"{p:6g}" for p in reference))
    print("  Living /24  ", *(f"{a:6}" for a, _ in series))
    print("  Fast /24    ", *(f"{b:6}" for _, b in series))
    positions = [p for p, (a, b) in zip(reference, series) if b > a]
    require(positions == [13.5], "Unexpected Figure 7 crossover")
    print(f"  Fast Living led only at {positions[0]:.2f} m.")


def check(include_spacing=True):
    print("Act III | sensitivity, adversarial challenge and practice")
    vault()
    challenge(read_rows(EVIDENCE / "controls/spring_challenge.csv"))
    spring(read_rows(EVIDENCE / "supplement/spring.csv"))
    practice(read_rows(EVIDENCE / "supplement/spring_practice.csv"))
    if include_spacing:
        spacing(read_rows(EVIDENCE / "spacing/matched.csv"))
