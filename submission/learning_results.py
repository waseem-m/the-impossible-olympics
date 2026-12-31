"""Act I. Scores and uncertainty across independent training seeds."""

import math
from collections import defaultdict
from itertools import pairwise
from statistics import fmean, stdev

from evidence_io import ROOT, close, read_rows, require

TABLES = ROOT / "finals/generated/tables"
COMPARE_SEEDS = {60017, 60033, 60049, 60065, 60081}
REWARD_SEEDS = {75217 + 41 * i for i in range(8)}
ROUNDS = (0, 64, 128, 256, 384, 512)

# Regression references from the original full-precision tables. Compute each
# statistic again below, before rounding to the precision used in print.
CURVES = {
    "MC": (
        -0.000205423250525,
        0.133473865044957,
        0.222901243115703,
        1.483529835092178,
        5.130635749257348,
        9.063874910649961,
    ),
    "Baseline": (
        -0.000205423250525,
        0.075179750340447,
        0.170945029593359,
        5.480076882335136,
        5.105661186882274,
        7.884903218020462,
    ),
    "TD": (
        -0.000205423250525,
        -0.025468898767931,
        0.059679671604953,
        0.135971518541971,
        0.339631125722635,
        0.546337571837537,
    ),
    "PPO": (
        -0.000205423250525,
        0.173632964262936,
        16.18070012849905,
        29.281490241254613,
        36.726350992963276,
        40.676171023508196,
    ),
}
ENDPOINTS = {
    "MC": (CURVES["MC"][-1], 4.195704094680466),
    "Baseline": (CURVES["Baseline"][-1], 9.419451681355442),
    "TD": (CURVES["TD"][-1], 0.5654473817037919),
    "PPO": (CURVES["PPO"][-1], 3.250317166227472),
    "td": (6.354163086075976, 5.044116728611324),
    "one_pass": (24.00464762962582, 2.71379256504752),
    "returns": (20.215231889585276, 3.47851385689318),
    "wide": (38.55677340478065, 5.983717866709799),
}
REWARDS = {
    "distance": (43.410645589227705, 10.417494395676503),
    "effort": (44.90708272975774, 7.164813473421105),
    "upright": (44.67590427787832, 9.837106754455013),
}


def seed_scores(rows, column, methods, seeds):
    """Return one observation per independent training seed and method."""
    scores = defaultdict(dict)
    for row in rows:
        name, seed = row[column], int(row["seed"])
        require(seed not in scores[name], f"Duplicate {name} seed {seed}")
        score = float(row["score"])
        require(math.isfinite(score), f"Invalid score for {name} seed {seed}")
        if "changed" in row:
            balanced = (float(row["fixed"]) + float(row["changed"])) / 2
            close(score, balanced, f"Wrong family weights for {name} seed {seed}")
        scores[name][seed] = score
    require(set(scores) == set(methods), f"Unexpected {column} cohort")
    for name in methods:
        require(set(scores[name]) == seeds, f"Unmatched seeds for {name}")
    return scores


def summarize(scores, expected):
    for method, (mean, sd) in expected.items():
        values = scores[method].values()
        close(fmean(values), mean, f"{method} mean")
        close(stdev(values), sd, f"{method} sample SD")
        print(f"  {method:10} {fmean(values):6.2f} ± {stdev(values):5.2f} m   n={len(values)}")


def algorithms():
    print("Act I | Figure 1 | 12.8 s Cat, mean metres by training round")
    data = defaultdict(list)
    for row in read_rows(TABLES / "algorithm_seed.csv"):
        data[int(row["round"])].append(row)
    require(set(data) == set(ROUNDS), "Unexpected training rounds")
    curves = {r: seed_scores(data[r], "method", CURVES, COMPARE_SEEDS) for r in ROUNDS}
    print("  Round     ", *(f"{r:8}" for r in ROUNDS))
    for method, reference in CURVES.items():
        values = []
        for r, target in zip(ROUNDS, reference, strict=True):
            value = fmean(curves[r][method].values())
            close(value, target, f"{method} at round {r}")
            values.append(value)
        print(f"  {method:10}", *(f"{v:8.4f}" for v in values))

    print("Tables 2–3 | mean ± sample SD | TD is actor–critic, td is PPO with λ = 0")
    scores = curves[512]
    variants = seed_scores(
        read_rows(TABLES / "components_seed.csv"),
        "variant",
        ("reference", "one_pass", "td", "returns", "wide"),
        COMPARE_SEEDS,
    )
    require(scores["PPO"] == variants.pop("reference"), "PPO reference mismatch")
    scores.update(variants)
    summarize(scores, ENDPOINTS)
    for method in ("MC", "Baseline", "TD", "one_pass", "td", "returns"):
        gaps = [scores["PPO"][s] - scores[method][s] for s in COMPARE_SEEDS]
        wins = sum(x > 0 for x in gaps)
        require(wins == 5, f"Expected five matched PPO wins against {method}")
        print(f"  PPO vs {method:9} {wins}/5 wins, mean gain {fmean(gaps):.2f} m, min {min(gaps):.2f} m")


def atlas(rows):
    """Apply the upright rule at the end of each command to one unchanged motion."""
    trace = list(rows)
    require([int(row["command"]) for row in trace] == list(range(257)), "Incomplete Atlas replay")
    distance = upright = 0.0
    for before, after in pairwise(trace):
        dx = float(after["x_m"]) - float(before["x_m"])
        distance += dx
        upright += min(dx, 0.0) if math.cos(float(after["pitch_rad"])) < 0 else dx
    close(distance, 62.37495760806185, "Atlas displacement")
    close(upright, 0.382131616337966, "Atlas upright credit")
    print(f"Figure 2 | Atlas, one ice replay | {distance:.2f} m travelled, {upright:.2f} m credited")


def rewards():
    print("Table 4 | upright credit across eight matched triplets")
    groups = defaultdict(list)
    for row in read_rows(TABLES / "credit_seed.csv"):
        groups[row["group"]].append(row)
    scores = {
        g: seed_scores(groups[g], "objective", REWARDS, REWARD_SEEDS)
        for g in ("fixed", "switch", "overall")
    }
    for method in REWARDS:
        for s in REWARD_SEEDS:
            balanced = (scores["fixed"][method][s] + scores["switch"][method][s]) / 2
            close(scores["overall"][method][s], balanced, f"{method} reward weights at seed {s}")
    overall = scores["overall"]
    summarize(overall, REWARDS)
    durations = {(r["objective"], int(r["seed"])): float(r["inverted"]) for r in groups["overall"]}
    gains = [overall["upright"][s] - overall["distance"][s] for s in REWARD_SEEDS]
    reduction = fmean(durations["distance", s] - durations["upright", s] for s in REWARD_SEEDS)
    close(reduction, 0.08780381944444447, "Mean reduction in inverted time")
    wins = sum(g > 0 for g in gains)
    criteria = (fmean(gains) >= 1, wins >= 6, reduction >= 0.25)
    require(wins == 6 and criteria == (True, True, False), "Reward decision changed")
    print(
        f"  Upright vs distance | {wins}/8 wins, {fmean(gains):+.2f} m, "
        f"{reduction:.3f} s less inverted | {sum(criteria)}/3 criteria met"
    )
