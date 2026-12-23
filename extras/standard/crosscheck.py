"""Independent arithmetic check for the audit. Requires Python 3.10+, no simulator.

Start from the published attempts, regroup by original career, recalculate all
14 registered paired tests using integer success differences, and reconcile
the costs and sensitivity checks. Does not tune, train or read private data.
"""

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import csv
import gzip
import json

HERE = Path(__file__).resolve().parent / "evidence"
RECORDS = HERE / "records"
TABLES = HERE / "tables"
BRACKETS = ("standard", "shifted", "novel")
CELLS = 96 * len(BRACKETS)


def rows(folder, stem):
    name = folder / f"{stem}.csv"
    if name.is_file():
        with name.open(newline="") as fin:
            yield from csv.DictReader(fin)
    else:
        with gzip.open(name.with_suffix(".csv.gz"), "rt", newline="") as fin:
            yield from csv.DictReader(fin)


def check_records():
    hashes = json.loads((RECORDS / "manifest.json").read_text())["files"]
    for name, digest in hashes.items():
        assert sha256((RECORDS / name).read_bytes()).hexdigest() == digest, name
    pilots = sorted((HERE / "pilot").glob("*/receipt.json"))
    assert len(pilots) == 8
    for name in pilots:
        meta = json.loads(name.read_text())
        assert meta["decisions"] == 1048576 and meta["optimizer"] == 28672
    return [json.loads(name.read_text()) for name in pilots]


def costs(pilots):
    def charge(title, items, steps="steps", updates="updates"):
        items = list(items)

        def total(k):
            assert items, title
            return sum(float(x[k]) for x in items)

        print(
            title,
            len(items),
            int(total(steps)),
            int(total(updates)),
            int(total("queries")) if all("queries" in item for item in items) else "n/a",
            round(total("cpu") / 3600, 4),
            round(total("wall") / 3600, 4),
        )

    print(
        "Study, records, new decisions, optimizer steps, motor teacher rows if recorded, worker CPU hours, summed worker elapsed hours"
    )
    phases = list(rows(RECORDS, "career_phases"))
    cont = list(rows(RECORDS, "continuations"))
    duration = list(rows(RECORDS, "duration"))
    for g in ("memory", "double"):
        charge(g, (r for r in duration if r["group"] == g), "decisions", "optimizer")
    charge("reconstruction", (r for r in phases if r["history"] == "historical"))
    charge("fresh careers", (r for r in phases if r["history"] != "historical"))
    for g in ("controls", "academy-", "specialist-", "parity"):
        charge(g, (r for r in cont if r["group"].startswith(g)))
    charge("sensor pilot", pilots, "decisions", "optimizer")
    rematch = [
        p for p in rows(RECORDS, "participants") if p["role"] == "last" and p["group"] == "rematch"
    ]
    charge("previous rematch", rematch, "additional")
    for arm in ("plain", "coach", "direct", "progressive"):
        cells = [x for x in duration if x["group"] == "memory" and x["method"] == arm]
        assert len(cells) == 16
        print(arm, "mean CPU s", round(sum(float(x["cpu"]) for x in cells) / 16, 2))
    bill = list(rows(RECORDS, "simulation_cost"))
    for col in (
        "requested",
        "requested_commands",
        "new_paths_lexical",
        "distinct_commands_lexical",
        "worker_cpu_s",
    ):
        print(col, round(sum(float(r[col]) for r in bill), 3))
    assert sum(int(x["steps"]) for x in phases if x["history"] != "historical") == 95944704


def read_finishes():
    # Map each exam key to the tick of a legal finish. Failures share one sentinel.
    finish = {}
    counts = Counter()
    for r in rows(RECORDS, "final"):
        a = r["actor"]
        offset = int(r["key"]) - 9300000
        assert 0 <= offset < 96
        k = 96 * BRACKETS.index(r["panel"]) + offset
        times = finish.setdefault(a, [None] * CELLS)
        assert times[k] is None
        ok = bool(int(r["success"]))
        assert ok == (r["status"] == "pass") == bool(r["finish"])
        lag = int(r["solver_stop"]) - int(r["stop"])
        assert lag == int(r["early_ticks"]) >= 0
        if lag:
            assert not ok and int(r["fall"]) == int(r["stop"])
        if lag > 3:
            counts["over_one_command"] += 1
        counts["max_gap_ticks"] = max(counts["max_gap_ticks"], lag)
        counts["earlier_end"] += int(lag > 0)
        counts["fall_flag_change"] += int(r["fall_mismatch"])
        counts["contacts_lost_at_8ms"] += int(r["endpoint2"] != r["endpoint8"])
        counts["disagree_solver"] += int(r["endpoint2"] != r["solver_hit"])
        counts["swept"] += int(r["sweep"] == "overlap")
        counts["native"] += int(r["native"])
        counts["strict"] += int(r["strict"])
        counts["pass"] += ok
        times[k] = int(r["finish"]) if ok else 6001
    assert len(finish) == 983 and all(None not in f for f in finish.values())
    print("Distinct actors", len(finish), "attempts", len(finish) * CELLS, dict(counts))
    staged = defaultdict(dict)
    for p in rows(RECORDS, "participants"):
        g, m, role = p["group"], p["method"], p["role"]
        if g == "spring" and role in ("early", "last"):
            g, m = "single", "early" if role == "early" else "late"
        elif role != "last":
            continue
        elif g in ("rematch", "controls"):
            g = "single"
        seed = p["seed"]
        assert seed not in staged[g, m]
        staged[g, m][seed] = finish[p["actor"][:20]]
    return staged


def signed_p(values):
    # Exact distribution of paired integer sums, including ties.
    dist = Counter({0: 1})
    for v in values:
        updated = Counter()
        for x, n in dist.items():
            updated[x + v] += n
            updated[x - v] += n
        dist = updated
    assert sum(dist.values()) == 2 ** len(values)
    return sum(n for x, n in dist.items() if abs(x) >= abs(sum(values))) / (2 ** len(values))


def paired(runs):
    tab = [r for r in rows(TABLES, "comparisons") if r["holm"]]
    assert len(tab) == 14
    family = []
    by_unit = {(r["contrast"], r["unit"]): r for r in rows(TABLES, "head_to_head_by_unit")}
    for r in tab:
        g = r["cohort"]
        L, R = runs[g, r["left"]], runs[g, r["right"]]
        assert L.keys() == R.keys() or (g == "single" and r["right"] == "early" and len(R) == 1)
        wins = ties = loss = 0
        changes = []
        for seed, a in L.items():
            b = R[seed] if seed in R else next(iter(R.values()))
            won = sum(x < y for x, y in zip(a, b, strict=True))
            lost = sum(x > y for x, y in zip(a, b, strict=True))
            drew = CELLS - won - lost
            ref = by_unit[r["contrast"], seed]
            assert (won, drew, lost) == tuple(int(ref[name]) for name in ("wins", "ties", "losses"))
            wins += won
            loss += lost
            ties += drew
            changes.append(b.count(6001) - a.count(6001))
        assert wins + ties + loss == len(L) * CELLS
        assert abs(float(r["effect"]) - 100 * sum(changes) / (CELLS * len(L))) < 0.000001
        p = signed_p(changes)
        assert abs(float(r["raw_p"]) - p) < 1e-10
        family.append((p, r["contrast"], float(r["holm"])))
        print(r["contrast"], "wins/ties/losses", wins, ties, loss)
    level = 0.0
    for i, (p, label, adjusted) in enumerate(sorted(family)):
        level = min(1, max(level, p * (len(family) - i)))
        assert abs(level - adjusted) < 1e-10, (label, level, adjusted)
    print("All 14 paired contrasts and exact multiplicity corrections agree.")


def roots(runs):
    # Reconstruct each root directly from its trial outcomes, then check the release.
    counted = defaultdict(Counter)
    for row in rows(RECORDS, "participants"):
        group, method = row["group"], row["method"]
        if group not in ("repeat", "archive") or row["role"] != "last":
            continue
        results = runs[group, method][row["seed"]]
        tally = counted[row["root"], method]
        tally["n"] += len(results)
        tally["pass"] += len(results) - results.count(6001)
    attempts = defaultdict(Counter)
    for r in rows(TABLES, "athletes"):
        if r["group"] not in ("repeat", "archive") or r["role"] != "last" or r["panel"] != "mean":
            continue
        cell = attempts[r["root"], r["method"]]
        cell["n"] += int(r["n"])
        cell["pass"] += int(r["passes"])
    assert counted == attempts and len(counted) == 60
    print("Earlier and later out of 288. PPO, Copy, KL and PPD out of 1152.")
    for root in sorted({key for key, _ in attempts}):
        scores = []
        for method in ("early", "late", "ppo", "copy", "anchor", "ppd"):
            cell = attempts[root, method]
            assert cell["n"] == CELLS * (1 if method in ("early", "late") else 4)
            scores.append(cell["pass"])
        print(root, *scores)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    costs(check_records())
    runs = read_finishes()
    paired(runs)
    roots(runs)
