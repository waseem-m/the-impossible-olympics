"""Verify the Wide pilot and the matched Living outcomes in Tables 7–9."""

import hashlib
import json
from collections import defaultdict
from typing import NamedTuple

from evidence_io import EVIDENCE, read_rows, require

SEEDS = range(208571, 208577)
SHORT, LONG = 6_291_456, 12_582_912
ARMS = ("ppo", "sd")
# Parent-only fingerprint from the original corrected independent receipts.
# Rebuild it below from the joined rows before counting any student outcomes.
PARENT_CASES = "f0a099cd753d8d1811dbeb733e7e136abf4be307c84e2878f8f3e1130e6b7335"
# Published targets, in order of appearance. Each entry gives PPO finishes,
# guided finishes and changes in retained, newly solved and total attempts.
EXPECTED = {
    (SHORT, 48, "hard"): (101, 192, 77, 14, 91),
    (LONG, 48, "hard"): (104, 177, 62, 11, 73),
    (LONG, 48, "ordinary"): (392, 393, 26, -25, 1),
    (LONG, 24, "hard"): (224, 237, 29, -16, 13),
    (LONG, 24, "ordinary"): (550, 516, -1, -33, -34),
}


def wide_pilot(rows):
    counts = {}
    for row in rows:
        arm = row["arm"]
        require(arm not in counts and int(row["attempts"]) == 48, f"Invalid Wide arm {arm}")
        counts[arm] = int(row["finishes"])
    parent = counts.pop("frozen-parent", None)
    require(parent == 46 and len(counts) == 6, "Table 7 requires one Wide baseline and six students")
    print(f"Table 7 | Wide validation, one frozen baseline of {parent}/48")
    for seed, expected in enumerate(((36, 37), (32, 43), (26, 47)), start=207731):
        pair = counts.get(f"{seed}-familiar"), counts.get(f"{seed}-randomized")
        require(pair == expected, f"Table 7 seed {seed}: expected {expected}, got {pair}")
        print(f"  {seed} familiar {pair[0]}, wider {pair[1]}, wider minus frozen {pair[1] - parent:+}")


def matched_panels(rows):
    """One physical case per row, shared by the parent and all 12 students."""
    groups = defaultdict(dict)
    identities = []
    outcomes = {"parent"} | {f"{seed}-{arm}" for seed in SEEDS for arm in ARMS}
    columns = outcomes | {"decisions", "distance_m", "tier", "key", "start", "physics", "layout"}
    for row in rows:
        require(row.keys() == columns, "Incorrect Living training seeds or case columns")
        panel = int(row["decisions"]), int(row["distance_m"]), row["tier"]
        key = int(row["key"])
        require(key not in groups[panel], f"Duplicate Living case {panel} {key}")
        require(all(row[c] in {"0", "1"} for c in outcomes), f"Invalid finish flag at {panel} {key}")
        identities.append(
            (*panel, key, row["start"], row["physics"], json.loads(row["layout"]), int(row["parent"]))
        )
        groups[panel][key] = {c: int(row[c]) for c in outcomes}

    require(groups.keys() == EXPECTED.keys(), "Missing or unexpected Living panels")
    for panel, cases in groups.items():
        size = 48 if panel[2] == "hard" else 96
        require(len(cases) == size, f"Expected {size} distinct starts on {panel}")
    # The same key may occur at both distances. Bind it to the full physical
    # case and the frozen parent's verdict, regardless of CSV row order.
    encoded = json.dumps(sorted(identities), separators=(",", ":")).encode()
    require(
        hashlib.sha256(encoded).hexdigest() == PARENT_CASES,
        "Living case, start, physics, layout or parent verdict differs from the source panel",
    )
    return groups


class Outcomes(NamedTuple):
    retained: int
    lost: int
    new: int
    finishes: int


def summarize(cases, seed, arm):
    parent = {key for key, row in cases.items() if row["parent"]}
    student = {key for key, row in cases.items() if row[f"{seed}-{arm}"]}
    return Outcomes(len(parent & student), len(parent - student), len(student - parent), len(student))


def verify_totals(result, successes, attempts):
    require(
        min(result) >= 0
        and result.retained + result.lost == successes
        and result.new <= attempts - successes
        and result.retained + result.new == result.finishes,
        f"Inconsistent Living retention or acquisition totals {result}",
    )


def short_results(cases, pairs, totals):
    require(
        totals == [Outcomes(55, 119, 46, 101), Outcomes(132, 42, 60, 192)],
        f"Table 8 decomposition changed to {totals}",
    )
    target = [(6, 35), (27, 30), (11, 29), (25, 31), (17, 38), (15, 29)]
    require([(a.finishes, b.finishes) for a, b in pairs] == target, "Figure 5 matched finishes changed")
    require(all(a.retained < b.retained for a, b in pairs), "Expected six guided retention wins")
    require(
        sum(a.new < b.new for a, b in pairs) == 3 and sum(a.new == b.new for a, b in pairs) == 1,
        "Expected three guided acquisition wins, one tie and two PPO wins",
    )

    parent = sum(row["parent"] for row in cases.values())
    print(f"  Figure 5 | parent {parent}/{len(cases)} | PPO → guided per seed")
    for seed, (a, b) in zip(SEEDS, pairs, strict=True):
        print(f"    {seed}  {a.finishes} → {b.finishes}   retained {a.retained} → {b.retained}")
    failed = [row for row in cases.values() if not row["parent"]]
    for arm, result in zip(ARMS, totals):
        solved = sum(any(row[f"{seed}-{arm}"] for seed in SEEDS) for row in failed)
        require((solved, len(failed)) == (18, 19), f"Distinct new Living cases changed for {arm}")
        label = "PPO" if arm == "ppo" else "PPO + SD"
        print(
            f"  {label} retained {result.retained}/{parent * len(SEEDS)}, lost {result.lost}, "
            f"new {result.new}/{len(failed) * len(SEEDS)} attempts on {solved}/{len(failed)} distinct misses"
        )


def check_living(rows):
    groups = matched_panels(rows)
    for panel, target in EXPECTED.items():
        # Transpose six (PPO, SD) pairs to pool counts within each arm.
        cases = groups[panel]
        pairs = [tuple(summarize(cases, seed, arm) for arm in ARMS) for seed in SEEDS]
        totals = [Outcomes(*map(sum, zip(*arm))) for arm in zip(*pairs)]
        attempts = len(cases) * len(SEEDS)
        successes = sum(row["parent"] for row in cases.values()) * len(SEEDS)
        for result in totals:
            verify_totals(result, successes, attempts)
        a, b = totals
        kept, new, net = b.retained - a.retained, b.new - a.new, b.finishes - a.finishes
        observed = a.finishes, b.finishes, kept, new, net
        require(
            observed == target and net == kept + new,
            f"Living {panel}: expected {target}, got {observed}",
        )
        age, distance, tier = panel
        label = "Figure 6 | " if (age, distance, tier) == (LONG, 48, "ordinary") else ""
        print(
            f"  {label}{age:,} decisions | {distance} m {tier} | PPO {a.finishes}/{attempts}, "
            f"guided {b.finishes}/{attempts} | retained {kept:+}, new {new:+}, net {net:+}"
        )
        if age == SHORT:
            short_results(cases, pairs, totals)
            print(f"  Retention accounts for {kept}/{net} ({kept / net:.1%}) of the difference.")
        elif distance == 48 and tier == "ordinary":
            require(
                (a.retained, a.new, b.retained, b.new) == (262, 130, 288, 105),
                "Figure 6 component counts changed",
            )
            print(f"    Retained {a.retained} → {b.retained}, new {a.new} → {b.new}")


def check():
    wide_pilot(read_rows(EVIDENCE / "controls/wide_pilot.csv"))
    print("Act IV | Tables 8–9 and Figures 5–6 | Living | six seed pairs, separate panels by budget")
    check_living(read_rows(EVIDENCE / "supplement/living.csv"))


if __name__ == "__main__":
    check()
