"""Act V. Select on validation alone, then compare fixed policies on fresh races."""

from collections import Counter, defaultdict
from math import isclose
from statistics import fmean

from evidence_io import EVIDENCE, ROOT, read_rows, require

RESULTS = ROOT / "docs/rl-study/corrected-replication"
ENDPOINTS = EVIDENCE / "endpoints"
DISTANCES = (24, 48)
TIERS = {"nominal": 32, "ordinary": 96, "hard": 48}
PANELS = {tier: 3 * n for tier, n in TIERS.items()}
NOMINEE = "Mix2-C-speed0.1-gae0.995-kl0-209102-12582912"
ATHLETES = {"Living": "Living", "Mix2": "Mix2", "Mix2C": NOMINEE}
AGES = (393216, 786432, 1179648, 1572864, 3145728, 6291456, 12582912)


def validation():
    """Rebuild the eligibility and ranking in correction.contracts.final_quality."""
    table = defaultdict(dict)
    careers = defaultdict(set)
    actors = {}

    def insert(name, row):
        cell = int(row["metres"]), row["tier"]
        n, successes = int(row["n"]), int(row["finishes"])
        rate, pace = float(row["rate"]), float(row["speed"])
        require(cell not in table[name], f"Duplicate validation cell for {name}")
        require(
            n == TIERS[cell[1]]
            and 0 <= successes <= n
            and successes / n == rate
            and 0 < pace < float("inf"),
            f"Invalid validation measurement for {name}",
        )
        require(actors.setdefault(name, row["actor"]) == row["actor"], f"Actor changed for {name}")
        table[name][cell] = rate, pace

    for row in read_rows(RESULTS / "trajectory.csv"):
        if row["stage"] == "Final" and row["split"] == "validation":
            name = f"{row['career']}-{row['seed']}-{row['age']}"
            careers[f"{row['career']}/{row['seed']}"].add(name)
            insert(name, row)
    arms = {name.split("/")[0] for name in careers}
    require(
        len(arms) == 8
        and set(careers) == {f"{arm}/{seed}" for arm in arms for seed in (209101, 209102, 209103)},
        "Final validation requires eight configurations and three matched seeds",
    )
    for career, names in careers.items():
        require(
            names == {f"{career.replace('/', '-')}-{age}" for age in AGES},
            f"Wrong checkpoint grid for {career}",
        )

    for row in read_rows(ENDPOINTS / "validation.csv"):
        insert(row["id"], row)
    require(
        len(table) == 172 and {"Living", "Mix1", "Mix2", "Mix3"} <= table.keys(),
        "Expected 168 checkpoints, three blends and Living",
    )
    for name, cells in table.items():
        require(
            set(cells) == {(m, t) for m in DISTANCES for t in TIERS}, f"Incomplete validation for {name}"
        )

    def quality(name):
        scores = table[name]
        living = table["Living"]
        eligible = all(
            scores[m, "ordinary"][0] >= living[m, "ordinary"][0] - 0.05
            and scores[m, "ordinary"][1] >= 0.97 * living[m, "ordinary"][1]
            and scores[m, "nominal"][0] >= living[m, "nominal"][0] - 0.05
            for m in DISTANCES
        )
        return (
            eligible,
            min(scores[m, "hard"][0] for m in DISTANCES),
            min(scores[m, "ordinary"][0] for m in DISTANCES),
            min(scores[m, "ordinary"][1] for m in DISTANCES),
        )

    # Original tie handling sorts identifiers before taking the first maximum.
    candidates = sorted(table.keys() - {"Living"})
    require(
        sum(quality(i)[0] for i in candidates) == 37 and max(candidates, key=quality) == NOMINEE,
        "Final nominee or eligibility changed",
    )
    expected = {}
    fallbacks = 0
    for career, names in careers.items():
        choice = max(sorted(names), key=quality)
        eligible = quality(choice)[0]
        fallbacks += not eligible
        fallback = career.split("-")[0]  # Same career's frozen parent, never another seed.
        expected[career] = (str(eligible), choice, choice if eligible else fallback)
    audit = {(career, m): item for career, item in expected.items() for m in DISTANCES}
    for row in read_rows(RESULTS / "Final-selection.csv"):
        key = row["career"], int(row["metres"])
        require(
            audit.pop(key, None) == (row["passed"], row["registered"], row["qualified"]),
            f"Selection mismatch for {key}",
        )
    require(not audit and fallbacks == 5, "Incomplete Final selection or incorrect fallback count")
    print("  Validation | 37/171 eligible, 5/24 parent fallbacks, nominee Mix2-C seed 209102")
    return actors


def matched_cases(rows):
    """Replay the registered order within tiers, excluding the separate nominal races."""
    cases = defaultdict(dict)
    for row in rows:
        block, metres, key = (int(row[field]) for field in ("block", "metres", "key"))
        tier = row["tier"]
        offset = key - (2132000000 + block * 1000)
        valid = 32 <= offset < 128 if tier == "ordinary" else tier == "hard" and 128 <= offset < 176
        require(metres in DISTANCES and block in range(3) and valid, f"Invalid scenario {key}")
        panel = cases[metres, tier]
        require(key not in panel, f"Duplicate {metres} m scenario {key}")
        for actor in ATHLETES:
            time, failure = row[actor + "_s"], row[actor + "_failure"]
            if time:
                valid = not failure and 0 < float(time) <= metres / 2
            else:
                valid = failure in {"contact", "fall", "missed_clearance"}
            require(valid, f"Invalid {actor} outcome for {metres} m scenario {key}")
        panel[key] = row
    for metres in DISTANCES:
        for tier in ("ordinary", "hard"):
            require(len(cases[metres, tier]) == 3 * TIERS[tier], f"Incomplete {metres} m {tier}")
    return {cell: [panel[k] for k in sorted(panel)] for cell, panel in cases.items()}


# Retained (joint), gained, lost, mean paired speed change in m/s. The columns
# compare the same nominee with two references on different joint-finish sets.
REFERENCE = {
    (24, "ordinary", "Mix2"): (262, 26, 0, -0.044764761874746276),
    (24, "hard", "Mix2"): (98, 19, 12, -0.023894076782084585),
    (48, "ordinary", "Mix2"): (179, 92, 10, -0.02593580877938069),
    (48, "hard", "Mix2"): (56, 35, 15, 0.007904653333849139),
    (24, "ordinary", "Living"): (261, 27, 0, -0.01132918995848298),
    (24, "hard", "Living"): (97, 20, 26, 0.1539656052005085),
    (48, "ordinary", "Living"): (194, 77, 12, 0.016990196232479965),
    (48, "hard", "Living"): (58, 33, 37, 0.19040021799048698),
}


def contrast(panel, metres, tier, baseline):
    times = [(r["Mix2C_s"], r[baseline + "_s"]) for r in panel]
    changes = [int(bool(a)) - int(bool(b)) for a, b in times]
    gaps = [metres / float(a) - metres / float(b) for a, b in times if a and b]
    retained, gained, lost = len(gaps), changes.count(1), changes.count(-1)
    target = REFERENCE[metres, tier, baseline]
    require(
        (retained, gained, lost) == target[:3]
        and retained >= 20
        and isclose(fmean(gaps), target[3], rel_tol=0, abs_tol=1e-12),
        f"Paired outcomes or pace changed against {baseline} on {metres} m {tier}",
    )
    return retained, gained, lost, fmean(gaps)


def confirmation(rows):
    """Use integer counts. Marginal totals cannot recover joint finishing speeds."""
    finishes = defaultdict(dict)
    for row in rows:
        name, tier, metres = row["id"], row["tier"], int(row["metres"])
        size, count = int(row["n"]), int(row["finishes"])
        require(PANELS.get(tier) == size and 0 <= count <= size, f"Wrong panel for {name}")
        require(isclose(count / size, float(row["rate"])), f"Inconsistent rate for {name}")
        require((metres, tier) not in finishes[name], f"Duplicate panel for {name}")
        finishes[name][metres, tier] = count
    for name, panels in finishes.items():
        require(
            set(panels) == {(m, t) for m in (24, 48) for t in PANELS}, f"Incomplete panels for {name}"
        )
    # A coherent rate and count can still disagree with the report. Verify
    # integer totals for the published athletes independently of row order.
    targets = {
        "Living": (96, 261, 123, 76, 206, 95),
        "Mix2": (83, 262, 110, 70, 189, 71),
        NOMINEE: (96, 288, 117, 95, 271, 91),
    }
    for name, reference in targets.items():
        actual = tuple(finishes[name][m, t] for m in (24, 48) for t in PANELS)
        require(actual == reference, f"Published finishes changed for {name}: {actual}")
    require(len(finishes) == 78, "Incomplete Final Robustness roster")
    return finishes


def check():
    print("Tables 10–11 | Final Robustness, corrected Biped hurdles")
    actors = validation()
    cases = matched_cases(read_rows(ENDPOINTS / "final.csv"))
    # Reconcile each marginal with the separately published full roster.
    roster = list(read_rows(RESULTS / "Final-confirmation.csv"))
    counts = confirmation(roster)
    scores = {(r["id"], int(r["metres"]), r["tier"]): r for r in roster}
    for metres in DISTANCES:
        for tier, n in PANELS.items():
            results = "   ".join(
                f"{label} {counts[name][metres, tier]}/{n}" for label, name in ATHLETES.items()
            )
            print(f"  {metres} m {tier:8} | {results}")
    for (metres, tier), panel in sorted(cases.items()):
        for actor, name in ATHLETES.items():
            row = scores[name, metres, tier]
            speeds = [metres / float(r[actor + "_s"]) for r in panel if r[actor + "_s"]]
            require(
                row["actor"] == actors[name]
                and int(row["n"]) == len(panel)
                and int(row["finishes"]) == len(speeds)
                and isclose(float(row["speed"]), fmean(speeds), rel_tol=0, abs_tol=1e-12),
                f"Marginal mismatch for {actor} on {metres} m {tier}",
            )
        for ref in ("Mix2", "Living"):
            joint, gain, loss, delta = contrast(panel, metres, tier, ref)
            print(
                f"  {metres} m {tier:8} vs {ref:6} | {joint} retained, {gain} gained, "
                f"{loss} lost | {100 * (gain - loss) / len(panel):+.2f} pp, {delta:+.4f} m/s joint"
            )
    failures = Counter(r["Mix2C_failure"] for r in cases[48, "hard"] if r["Mix2C_failure"])
    require(
        failures == {"contact": 43, "fall": 5, "missed_clearance": 5},
        "Mix2-C hard 48 m failure breakdown changed",
    )
    print("  Hard 48 m | 43 contacts, 5 falls, 5 missed clearances")


def bootstrap(ci):
    """Call the original NumPy implementation, only on the full verification route."""
    cases = matched_cases(read_rows(ENDPOINTS / "final.csv"))
    bounds = {
        "ordinary": [0.1597222222222222, 0.2951388888888889],
        "hard": [-0.1597222222222222, 0.0973090277777781],
    }
    for tier, target in bounds.items():
        changes = [int(bool(r["Mix2C_s"])) - int(bool(r["Living_s"])) for r in cases[48, tier]]
        interval = ci(changes, alpha=0.025)
        require(
            all(isclose(x, y, rel_tol=0, abs_tol=1e-12) for x, y in zip(interval, target, strict=True)),
            f"Table 11 interval for {tier}",
        )
        print(f"Table 11 | 48 m {tier} 97.5% CI [{100 * interval[0]:+.1f}, {100 * interval[1]:+.1f}] pp")


if __name__ == "__main__":
    from fixed_race.report import ci

    bootstrap(ci)
