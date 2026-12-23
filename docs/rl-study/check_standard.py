"""Reconcile the 1.1 main block with the later independent audit, without simulating."""
from collections import Counter
import csv
from pathlib import Path

BASE = Path(__file__).resolve().parent
TABLE = BASE.parents[1] / "extras/standard/evidence/tables"


def rows(name, folder=TABLE):
    with (folder / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def verify():
    # 1.1 compressed judging across actors. The other six extracts are unaltered rows.
    for f in sorted((BASE / "exam").glob("*.csv")):
        if f.stem == "judging":
            continue
        before = rows(f.stem, f.parent)
        after = rows(f.stem)
        assert before[0].keys() == after[0].keys()
        assert not (Counter(tuple(x.items()) for x in before) -
                    Counter(tuple(x.items()) for x in after)), f.stem
    judges = rows("judging")
    assert len({r["actor"] for r in judges}) == 983
    assert len({(r["actor"], r["panel"]) for r in judges}) == len(judges) == 983*3
    for key, n in zip("n passed sensitive strict swept boundary_mismatch hit8_mismatch solver_mismatch".split(),
                      (283104, 66606, 124, 66482, 11, 23, 589, 10)):
        assert sum(int(r[key]) for r in judges) == n, key
    differences = sorted((float(r["raw_p"]), r["contrast"], float(r["holm"]))
                         for r in rows("comparisons") if r["holm"])
    assert len(differences) == 14
    prev = 0.
    for i, (p, contrast, adjusted) in enumerate(differences):
        prev = min(1., max(prev, p*(len(differences)-i)))
        assert abs(prev-adjusted) < 1e-7, contrast
    assert [c for _, c, a in differences if a < .05] == ["memory/coach-plain"]
    board = rows("board")
    results = rows("recovery_by_unit")
    acts = "late-ppo cautious tether critic historical late-copy late-anchor late-ppd".split()
    buckets = "lost newer both neither".split()
    print("Restoration, newer, both, neither, total")
    for arm, goal in zip(acts, (1517, 1570, 1588, 1599, 1587, 1933, 1936, 1930)):
        count = []
        for k, n in zip(buckets, (576, 216, 1368, 144)):
            r = [x for x in results if (x["group"], x["method"], x["panel"], x["bucket"])
                 == ("single", arm, "mean", k)]
            assert len({x["unit"] for x in r}) == len(r) == 8
            assert sum(int(x["eligible"]) for x in r) == n
            count.append(sum(int(x["passed"]) for x in r))
        assert sum(count) == goal
        print(arm, *count, goal)
    for key, n, totals in (("archive", 4, [496,227,960,1958,1852,1504]),
                           ("repeat", 6, [93,135,669,397,416,394])):
        for i, name in enumerate("early late ppo copy anchor ppd".split()):
            r, = [r for r in board if (r["group"],r["role"],r["panel"],r["method"])
                  == (key,"last","mean",name)]
            assert (int(r["units"]), int(r["passes"]), int(r["n"])) == (
                n, totals[i], 288*n*(4 if i>=2 else 1))
        print(key, *totals)
    print("Verified continuity, contact totals, 14 adjusted tests and independent cohorts.")


if __name__ == "__main__":
    verify()
