"""Act II. Keep the timed panel and the two hard fixed-distance panels separate."""

import gzip
import json
from collections import Counter, defaultdict
from math import isfinite
from statistics import fmean

from evidence_io import EVIDENCE, ROOT, close, read_rows, require

SEEDS = (101, 67112, 67129)
ARMS = ("T1", "T5", "T6")
SWITCHES = {"to_moon", "to_ice", "to_leg", "moon_ice", "ice_moon"}
TIMED = ROOT / "extras/tier1/evidence/scores/cat-running.json.gz"
CONTROLS = EVIDENCE / "controls"


def match_races(records, events=SWITCHES):
    """Match a race by seed, event, reset key, initial state and scheduled exposure."""
    races = defaultdict(dict)
    for record in records:
        arm = record["arm"]
        if record["kind"] != "final" or record["split"] != "ordinary" or arm not in ARMS:
            continue
        for row in record["rows"]:
            if row["event"] not in events:
                continue
            key = (record["seed"], row["event"], row["key"])
            require(arm not in races[key], f"Duplicate {arm} race {key}")
            races[key][arm] = row

    for key, lanes in races.items():
        require(set(lanes) == set(ARMS), f"Incomplete race {key}")
        for row in lanes.values():
            require(
                all(row.get(k) == lanes["T1"].get(k) for k in ("start", "plan", "onset")),
                f"Unmatched start or course {key}",
            )
            require(isfinite(row["metres"]), f"Invalid displacement {key}")
    return races


def timed():
    print("Act II | Figure 3 and Table 5 | timed Cat, 20 s")
    events = SWITCHES | {"earth"}
    with gzip.open(TIMED) as source:
        races = match_races(json.load(source)["records"], events)
    expected = {(s, e, k) for s in SEEDS for e in events for k in range(6230000, 6230096)}
    require(races.keys() == expected, "Wrong timed Cat seed, event or start set")

    # This is a selected example in the timed panel, not another training seed.
    for event, target in (
        ("earth", (67.25396465075342, 82.17828102233, 119.2834678084497, 133.7164696898332)),
        ("to_leg", (67.25396465075342, 75.94195211052174, 75.98843358613473, 75.9813165709769)),
    ):
        sample = races[101, event, 6230006]["T1"]
        require(
            sample["onset"] == 11 and sample["start"] == races[101, "earth", 6230006]["T1"]["start"],
            "Figure 3 requires the same start and a switch at 11 seconds",
        )
        points = [sample[k] for k in ("at_a", "at_a2", "at_b", "metres")]
        for x, ref in zip(points, target, strict=True):
            close(x, ref, f"{event} position")
        print(f"  {event:6} 11, 13, 18, 20 s |", *(f"{x:.2f}" for x in points), "m")
        if event == "to_leg":
            print(f"  Final seven seconds | {(points[3] - points[1]) * 100:.2f} cm net progress")

    switching = [v for (_, event, _), v in races.items() if event in SWITCHES]
    wins = Counter()
    for lanes in switching:
        best = max(row["metres"] for row in lanes.values())
        first = [arm for arm, row in lanes.items() if row["metres"] == best]
        wins[first[0] if len(first) == 1 else "tie"] += 1
    require(wins == {"T1": 1004, "T5": 258, "T6": 178}, f"Timed wins changed: {wins}")
    targets = (103.75726881613545, 83.76483219567216, 78.72736608230117)
    for arm, target in zip(ARMS, targets, strict=True):
        distance = fmean(lanes[arm]["metres"] for lanes in switching)
        close(distance, target, f"{arm} timed distance")
        print(f"  {arm}  {distance:6.2f} m   {wins[arm]:4}/{len(switching):,} wins")


def single_pair(rows):
    """Compare pace only on joint successes of the illustrative frozen pair."""
    rows = list(rows)
    keys = {int(r["key"]) for r in rows}
    require(len(rows) == 64 and keys == set(range(2131601160, 2131601224)), "Wrong Cat example panel")
    times = []
    failures = Counter()
    for r in rows:
        require(0 < float(r["T6_s"]) <= 40, "Missing dynamic finish")
        if r["T1_s"]:
            require(not r["T1_failure"] and 0 < float(r["T1_s"]) <= 40, "Invalid Earth finish")
            times.append((float(r["T1_s"]), float(r["T6_s"])))
        else:
            failures[r["T1_failure"]] += 1
    require(
        failures == {"fall": 16, "stalled_timeout": 14, "progressing_timeout": 1},
        "Cat 110 m example failures changed",
    )
    faster = sum(a < b for a, b in times)
    speeds = [fmean(110 / t for t in lane) for lane in zip(*times)]
    require(len(times) == 33 and faster == 28, "Cat joint finishes or win count changed")
    close(speeds[0], 5.974659524225744, "Earth joint pace")
    close(speeds[1], 5.406635412343708, "Dynamic joint pace")
    print(f"Illustration only | 110 m hard, seed 67112 | Earth {len(times)}/64, dynamic 64/64")
    print(
        f"  Earth faster on {faster}/{len(times)} joint finishes | {speeds[0]:.3f} vs {speeds[1]:.3f} m/s"
    )


def supplementary(rows):
    print("Figure 4 | Supplementary matched evaluation | three seeds, hard, 64 starts each")
    counts = {}
    for r in rows:
        key = int(r["distance_m"]), r["training"], int(r["seed"])
        n = int(r["finishes"])
        require(
            key not in counts and int(r["attempts"]) == 64 and 0 <= n <= 64,
            f"Repeated or invalid supplementary count {key}",
        )
        counts[key] = n
    require(
        set(counts) == {(m, a, s) for m in (110, 220) for a in ARMS for s in SEEDS},
        "Wrong supplementary cohort",
    )
    for m, totals, gaps in ((110, (97, 143, 147), [-21, 16, 9]), (220, (40, 110, 117), [-28, 27, 8])):
        scores = tuple(sum(counts[m, a, s] for s in SEEDS) for a in ARMS)
        paired = [counts[m, "T6", s] - counts[m, "T5", s] for s in SEEDS]
        require(
            scores == totals
            and paired == gaps
            and all(counts[m, a, s] > counts[m, "T1", s] for a in ("T5", "T6") for s in SEEDS),
            f"{m} m hard supplementary comparison changed",
        )
        print(f"  {m} m | Earth, static, dynamic {scores} /192 | dynamic − static by seed {paired}")


def check():
    timed()
    single_pair(read_rows(CONTROLS / "cat_example.csv"))
    supplementary(read_rows(CONTROLS / "cat_hard.csv"))
