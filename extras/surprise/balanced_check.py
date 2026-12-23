"""Verify the exposure repair, both evaluation panels and the decision rule."""
import argparse
import json
from pathlib import Path
from statistics import mean

from surprise import course as c, check as ck, learner as l, pilot as p, rotation as r

BASE = c.RECORD / r.PHASE


def report(root, entries, raw=False):
    d, cost = ck.audit(root, entries)
    clocks = {}
    paired = []
    original = ck.read(c.RECORD / "pilot/summary.csv")
    protocols = 0
    for phase, a, s, n, keys, events in entries:
        folder = root / f"{phase}-{s}-{a}"
        info = json.loads((folder / "complete.json").read_bytes())
        assert info["stamp"] == r.stamp()
        if not s:
            continue
        clock = l.fingerprint([r.draw(s, n*l.STEPS+c.LIMIT+1)])
        assert info["fit"]["clock"] == clocks.setdefault(s, clock) == clock
        for line in ck.read(folder / "training.csv"):
            assert all(int(line[w]) == l.SIZE//4 for w in c.rn.WORLDS)
        for age, mark in ((n//2, "halfway"), (n, "final")):
            extra = (r.AUX if raw else root / "paired") / folder.name / str(age)
            assert c.sha(extra / "receipt.json") == info["paired"][str(age)]
            doc = json.loads((extra / "receipt.json").read_bytes())
            assert doc["model"] == info["fit"][mark] and doc["age"] == age
            assert c.sha(extra / "runs.csv") == doc["sums"]["runs.csv"]
            rows = ck.read(extra / "runs.csv")
            assert [(int(i["key"]), i["event"]) for i in rows] == [(k,e) for k in p.KEYS for e in events]
            assert sum(int(i["stop"]) for i in rows) == doc["decisions"]
            before = ck.read(c.RECORD / "pilot" / f"pilot-{s}-{a}" / "runs.csv")
            for u, v in zip(rows, before, strict=True):
                assert all(u[k] == v[k] for k in ("arm","seed","key","event","start","schedule"))
            for event in ("changes", *events):
                old = next(i for i in original if (int(i["seed"]), i["arm"], i["event"]) == (s, a, event))
                sub = [i for i in rows if (i["event"] != "earth" if event == "changes" else i["event"] == event)]
                delta = {f: mean(float(i[f]) for i in sub) - float(old[f]) for f in ck.SUMMARY}
                paired.append(dict(seed=s, arm=a, age=age, event=event, n=len(sub), **delta))
            protocols += doc["decisions"]
    assert set(clocks) == set(p.PILOT) and len(set(clocks.values())) == len(p.PILOT)
    summary = ck.totals(d, entries)
    return summary, cost, paired, protocols


def verify(root, raw=False):
    entries = r.jobs()
    summary, cost, paired, ticks = report(root, entries, raw)
    decision = ck.gate(summary)
    tables = (("summary", summary), ("cost", cost), ("paired_deltas", paired))
    if raw:
        ck.copy_units(root, BASE, entries)
        for source in sorted(r.AUX.glob("rotation-*/[0-9]*")):
            for name in ("runs.csv", "receipt.json"):
                file = source / name
                dest = BASE / "paired" / file.relative_to(r.AUX)
                dest.parent.mkdir(parents=True, exist_ok=True)
                with dest.open("xb") as f:
                    f.write(file.read_bytes())
                assert c.sha(file) == c.sha(dest)
        for name, rows in tables:
            c.write_csv(BASE / (name + ".csv"), rows)
        c.note(BASE / "decision.json", decision)
    else:
        for name, rows in tables:
            got = ck.read(root / (name + ".csv"))
            for u, v in zip(got, rows, strict=True):
                assert set(u) == set(rows[0])
                assert u == {k: str(v.get(k, "")) for k in u}
        assert json.loads((root / "decision.json").read_bytes()) == decision
    print("Motor decisions for practice, comparison with the pilot, new exams",
          sum(t.get("decisions", 0) for t in cost), ticks, sum(t["eval_ticks"] for t in cost))
    for row in summary:
        if row["event"] == "changes":
            print(row["arm"], row["seed"], round(row["metres"], 3),
                  round(row["finish"] * row["n"]), row["n"])
    for item in decision:
        print(item)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--export", action="store_true")
    opts = arg.parse_args()
    verify(c.OUT / r.PHASE if opts.export else BASE, opts.export)
