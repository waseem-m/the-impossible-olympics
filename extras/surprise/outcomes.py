"""Descriptive matched-start audit. Reuse sealed races without replay or selection."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean

BASE = Path(__file__).resolve().parent / "evidence"
EVENTS = ("earth", "moon", "ice", "leg", "mix")
TRAINED = ("ppo", "coach", "copy", "label")


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def pairs(group, focus, reference, seed, event):
    arm = group[seed, focus]
    other = group[seed if reference in TRAINED else 0, reference]
    assert arm.keys() == other.keys()
    cases = [i for i in arm if (i[1] != "earth" if event == "changes" else i[1] == event)]
    out = dict(seed=seed, arm=focus, versus=reference, event=event, pairs=len(cases))
    wins = losses = kept = failed = both_off = extra = 0
    for k in cases:
        x, y = arm[k], other[k]
        assert x["start"] == y["start"] and x["schedule"] == y["schedule"]
        a, b = int(x["finish"]), int(y["finish"])
        wins += a > b
        losses += a < b
        kept += a == b == 1
        failed += a == b == 0
        unseen = all(group[0, ref][k]["finish"] == "0" for ref in ("dark", "present"))
        both_off += unseen
        extra += unseen and a == 1
    assert wins + losses + kept + failed == len(cases)
    out.update(gained=wins, lost=losses, kept=kept, neither=failed,
               both_parents_failed=both_off, passed_when_both_failed=extra)
    for f in ("metres", "finish", "reaches", "survives", "restored", "steady",
              "pre", "initial", "interval", "recovery"):
        out[f] = mean(float(arm[k][f]) - float(other[k][f]) for k in cases)
    assert abs(out["finish"]*len(cases) - wins + losses) < 1e-9
    return out


def contrasts(phase):
    group = defaultdict(dict)
    for file in sorted(phase.glob(f"{phase.name}-*/*runs.csv")):
        for row in rows(file):
            arm = group[int(row["seed"]), row["arm"]]
            key = int(row["key"]), row["event"]
            assert key not in arm
            arm[key] = row
    assert group.keys() == {(s, a) for a in TRAINED for s in (9511,9512)} | {(0,"dark"),(0,"present")}
    assert {k[1] for k in group[0,"dark"]} == set(EVENTS)
    return [pairs(group, arm, ref, seed, event)
            for seed in (9511,9512)
            for arm in TRAINED
            for ref in ("dark", "present", "ppo") if ref != arm
            for event in ("changes", *EVENTS)]


def verify(folder, write):
    data = contrasts(folder)
    path = folder / "contrasts.csv"
    if write:
        with path.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    assert rows(path) == [{k: str(v) for k,v in row.items()} for row in data]
    for name in TRAINED:
        paired = [r for r in data if r["event"]=="changes" and r["arm"]==name]
        keep = [r for r in paired if r["versus"]=="dark"]
        print(folder.name, name, "Dark gains/losses, retained, new to both/possible",
              *(sum(r[k] for r in keep) for k in
                  ("gained","lost","kept","passed_when_both_failed","both_parents_failed")))
        for ref in ("ppo","present"):
            subset = [r for r in paired if r["versus"]==ref]
            if not subset:
                continue
            print("  vs", ref, "distance, first 2s, intervention and recovery deltas",
                  *(round(mean(r[k] for r in subset),3) for k in
                    ("metres","initial","interval","recovery")),
                  "gains, losses", *(sum(r[k] for r in subset) for k in ("gained","lost")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export",action="store_true")
    ap.add_argument("--phase",choices=("pilot","rotation"),nargs="+",default=["pilot","rotation"])
    ap.add_argument("--evidence",type=Path,default=BASE)
    args = ap.parse_args()
    for name in args.phase:
        verify(args.evidence / name, args.export)
