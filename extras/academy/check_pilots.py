"""Recompute the feasibility and selection evidence using only the public pilot cells."""
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"academy/evidence"
LESSONS = "stand recover up run stride low medium race".split()


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rows(name):
    with (DATA/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def main():
    if not __debug__:
        raise SystemExit("Run this check without Python optimization")
    for name in ("screen","confirm"):
        for line in (DATA/(name+".sha256")).read_text().splitlines():
            h,path = line.split("  ",1)
            file = DATA/"choice.json" if path=="results/academy/choice.json" else ROOT/path
            assert digest(file) == h, path
    tables = defaultdict(list)
    all_trials = 0
    cells = set()
    for r in rows("pilots"):
        n = int(r["starts"])
        assert all(0<=int(r[k])<=n for k in ("passed","falls","hits"))
        assert 0 <= float(r["valid_prefix"]) <= float(r["jumps"]) <= 3
        cell = tuple(r[k] for k in ("set","arm","seed","slot","task"))
        assert cell not in cells
        cells.add(cell)
        tables[r["set"]].append(r)
        all_trials += n
    assert len(cells)==268 and all_trials==3852
    totals = rows("prep")
    assert len(totals)==20
    cost = sum(int(r["steps"]) for r in totals)
    assert cost==45088768
    initial = defaultdict(set)
    scores = {}
    selection = json.loads((DATA/"choice.json").read_text())
    hardware = json.loads((DATA/"hardware.json").read_text())
    for rate in ("22","34"):
        book = rows(f"rate{rate}-ledger")
        keys = {(r["arm"],r["seed"]) for r in book}
        assert len(keys)==len(book)==14
        for r in book:
            n = int(r["decisions"])
            assert sum(int(r[k]) for k in LESSONS)==n==128*32768
            cost += n
            initial[r["seed"]].add(r["initial"])
            if (rate,r["arm"],r["seed"])==("22","academy","3201"):
                assert hardware["policy"]==r["final"]
        trials = tables["eval"+rate]
        assert len(trials)==14 and keys=={(r["arm"],r["seed"]) for r in trials}
        assert all(int(r["starts"])==24 and r["task"]=="race" and r["slot"]=="128" for r in trials)
        scores[rate]=mean((int(r["passed"])/24+float(r["valid_prefix"])/3)/2 for r in trials)
        assert abs(scores[rate]-selection["scores"][rate])<2e-9
        finish = sum(int(r["passed"]) for r in trials)
        print(rate, "legal",finish,"of 336, score",round(scores[rate],6))
        long, = tables["horizon"+rate]
        assert long["starts"]=="24" and long["slot"]=="256" and long["passed"]==("3" if rate=="22" else "1")
        print("  duration check",long["passed"],"of 24, prefix",long["valid_prefix"])
    assert all(len(h)==1 for h in initial.values()) and len(initial)==2
    assert int(max(scores,key=scores.get))==selection["winner"]==22
    assert cost==162529280
    for r in hardware["rows"]:
        assert abs(median(r["runs_us"])-r["median_us"])<=.001
    print(len(cells),"pilot cells,",all_trials,"exam trials,",cost,"decisions. Both source locks match.")


if __name__ == "__main__":
    main()
