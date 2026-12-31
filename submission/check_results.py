"""Recalculate selected course-report results using only Python's standard library."""
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean, stdev

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "finals/generated/tables"
SCORES = ROOT / "extras/tier1/evidence/scores"
CORRECTED = ROOT / "docs/rl-study/corrected-replication"
COMPARE_SEEDS = {60017, 60033, 60049, 60065, 60081}
SWITCHES = {"to_moon", "to_ice", "to_leg", "moon_ice", "ice_moon"}
ARMS = ("T1", "T5", "T6")
NOMINEE = "Mix2-C-speed0.1-gae0.995-kl0-209102-12582912"
PANELS = {"nominal": 96, "ordinary": 288, "hard": 144}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as source:
        yield from csv.DictReader(source)


def seed_scores(rows, column, methods, seeds):
    """Give each independent training seed one vote in its method's summary."""
    scores = defaultdict(dict)
    for row in rows:
        name, seed = row[column], int(row["seed"])
        require(seed not in scores[name], f"Duplicate {name} seed {seed}")
        score = float(row["score"])
        require(isfinite(score), f"Invalid score for {name} seed {seed}")
        if "changed" in row:
            # The study balances families despite unequal numbers of courses.
            balanced = (float(row["fixed"]) + float(row["changed"])) / 2
            require(isclose(score, balanced), f"Wrong family weights for {name} seed {seed}")
        scores[name][seed] = score
    require(set(scores) == set(methods), f"Unexpected {column} cohort")
    for name in methods:
        require(set(scores[name]) == seeds, f"Unmatched seeds for {name}")
        values = scores[name].values()
        print(f"  {name:12} {fmean(values):6.2f} ± {stdev(values):5.2f} m   n={len(values)}")
    return scores


def cat_training():
    print("12.8 s Cat | mean ± sample SD across seeds")
    algorithms = read_rows(TABLES / "algorithm_seed.csv")
    main = seed_scores((r for r in algorithms if r["round"] == "512"), "method",
                       ("MC", "Baseline", "TD", "PPO"), COMPARE_SEEDS)
    variants = seed_scores(read_rows(TABLES / "components_seed.csv"), "variant",
                           ("reference", "one_pass", "td", "returns", "wide"), COMPARE_SEEDS)
    require(main["PPO"] == variants["reference"], "PPO reference mismatch")
    print("Cat reward study | credited distance, mean ± sample SD across seeds")
    credit = read_rows(TABLES / "credit_seed.csv")
    seed_scores((r for r in credit if r["group"] == "overall"), "objective",
                ("distance", "effort", "upright"), {75217 + 41 * i for i in range(8)})


def match_races(records):
    """Match by seed, event and reset key, independently of stored row order."""
    races = defaultdict(dict)
    for record in records:
        arm = record["arm"]
        if record["kind"] != "final" or record["split"] != "ordinary" or arm not in ARMS:
            continue
        for row in record["rows"]:
            if row["event"] not in SWITCHES:
                continue
            key = (record["seed"], row["event"], row["key"])
            require(arm not in races[key], f"Duplicate {arm} race {key}")
            races[key][arm] = row

    for key, lanes in races.items():
        require(set(lanes) == set(ARMS), f"Incomplete race {key}")
        for row in lanes.values():
            require(row["start"] == lanes["T1"]["start"] and row["plan"] == lanes["T1"]["plan"],
                    f"Unmatched start or course {key}")
            require(isfinite(row["metres"]), f"Invalid displacement {key}")
    return races


def cat_switches():
    packet = (SCORES / "cat-running.json.gz").read_bytes()
    expected = json.loads((SCORES / "digest.json").read_text())["cat-running"]
    require(hashlib.sha256(packet).hexdigest() == expected, "Cat evidence digest mismatch")
    races = match_races(json.loads(gzip.decompress(packet))["records"])
    counts = Counter((seed, event) for seed, event, _ in races)
    require(counts == {(s, e): 96 for s in (101, 67112, 67129) for e in SWITCHES},
            "Incomplete switching panel")
    wins = Counter()
    for lanes in races.values():
        best = max(row["metres"] for row in lanes.values())
        first = [arm for arm, row in lanes.items() if row["metres"] == best]
        wins[first[0] if len(first) == 1 else "tie"] += 1
    print(f"20 s Cat | {len(races):,} matched switches, {wins['tie']} ties")
    for arm in ARMS:
        distance = fmean(lanes[arm]["metres"] for lanes in races.values())
        print(f"  {arm}  {distance:6.2f} m   {wins[arm]:4} outright wins")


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
        require(set(panels) == {(m, t) for m in (24, 48) for t in PANELS},
                f"Incomplete panels for {name}")
    return finishes


def biped_hurdles():
    counts = confirmation(read_rows(CORRECTED / "Final-confirmation.csv"))
    require(len(counts) == 78, "Incomplete Final Robustness roster")
    print("Corrected Biped hurdles | legal finishes | nominee minus Living")
    for distance in (24, 48):
        for tier, size in PANELS.items():
            living, parent, nominee = (counts[name][distance, tier]
                                       for name in ("Living", "Mix2", NOMINEE))
            change = 100 * (nominee - living) / size
            print(f"  {distance} m {tier:8}  Living {living}/{size}   Mix2 {parent}/{size}   "
                  f"nominee {nominee}/{size}   {change:+.2f} pp")


if __name__ == "__main__":
    cat_training()
    cat_switches()
    biped_hurdles()
