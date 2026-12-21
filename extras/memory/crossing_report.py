"""Where unbroken hurdle streaks end, with paired middle-bar counterfactuals."""
import argparse
from collections import Counter
import csv
import gzip
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from academy.analysis import estimate, save
from academy.train import sha
from memory import crossing
from memory.crossing import COHORT, CONDITIONS, SEEDS, PASSKEYS, GHOST, HOME, published


def pack(source, out):
    receipt = json.loads((source / "receipt.json").read_text())
    assert not receipt["quick"]
    assert receipt["original"] == sha(HOME / "evidence/confirm.npz")
    assert receipt["source"] == sha(Path(crossing.__file__))
    out.mkdir(parents=True, exist_ok=False)
    header, buf = None, []
    for s in SEEDS:
        path = source / f"{s}.csv"
        assert sha(path) == receipt["outputs"][path.name]
        columns, *rows = path.read_text().splitlines(keepends=True)
        if not header:
            header = columns
        assert columns == header
        buf.extend(rows)
    assert len(buf) == receipt["rows"]
    compressed = gzip.compress((header + "".join(buf)).encode(), mtime=0)
    (out / "trials.csv.gz").write_bytes(compressed)
    (out / "receipt.json").write_bytes((source / "receipt.json").read_bytes())


def read(folder):
    receipt = json.loads((folder / "receipt.json").read_text())
    assert receipt["source"] == sha(Path(crossing.__file__))
    assert receipt["original"] == sha(HOME / "evidence/confirm.npz")
    with gzip.open(folder / "trials.csv.gz", "rt") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == receipt["rows"] == len(COHORT)*len(SEEDS)*len(PASSKEYS)*len(CONDITIONS)
    grouped = {}
    truth = published()
    pool = {}
    for r in rows:
        s, a, k = int(r["seed"]), r["arm"], int(r["key"])
        assert s in SEEDS and a in COHORT and k in PASSKEYS
        pool.setdefault(s, []).append(r)
        trials = grouped.setdefault((a, s, k), {})
        assert r["mode"] in CONDITIONS and r["mode"] not in trials
        trials[r["mode"]] = r
        arrival = int(r["arrival"])
        assert int(r["arrive"]) == int(0 <= arrival <= int(r["stop"]) and arrival != int(r["fall"]))
        if r["mode"] in GHOST:
            assert int(r["prefix"]) == int(r["finish"]) == -1
        if r["mode"] == "solid":
            t = truth[a, s, k]
            assert t["prefix"] == int(r["prefix"]) and t["success"] == int(r["finish"])
            assert t["metres"] == float(r["metres"]) and t["fall"] == int(r["fall"])
    for s, lines in pool.items():
        out = StringIO()
        w = csv.DictWriter(out, fieldnames=list(lines[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(lines)
        from hashlib import sha256
        assert receipt["outputs"][f"{s}.csv"] == sha256(out.getvalue().encode()).hexdigest()
    for block in grouped.values():
        assert tuple(block) == CONDITIONS
        for field in ["cue", "cue_height", "cue_tilt", "cue_speed", "legal_at_cue"]:
            assert len({z[field] for z in block.values()}) == 1
        if block["solid"]["cue"] == "-1":
            assert not int(block["solid"]["legal_at_cue"])
            assert len({z["trace"] for z in block.values()}) == 1
    return grouped


def summarize(data, out):
    effects, counts, reasons, stages, entries, shifts = [], [], [], [], [], []
    for arm in COHORT:
        blocks = [data[arm, s, k] for s in SEEDS for k in PASSKEYS]
        def array(variant, field):
            return np.array([int(b[variant][field]) for b in blocks]).reshape(len(SEEDS), -1)
        official = [b["solid"] for b in blocks]
        pref = array("solid", "prefix")
        landed = array("solid", "legal_at_cue").astype(bool)
        for i in range(4):
            first = [r for r in official if int(r["prefix"]) == i]
            reasons_here = Counter(r["failure"] for r in first)
            n = int((pref >= i).sum())
            after = int((pref >= i+1).sum()) if i < 3 else int(array("solid", "finish").sum())
            stages.append(dict(arm=arm, before=i, at_risk=n, advanced=after, failed=n-after))
            for reason, num in sorted(reasons_here.items()):
                if reason != "pass":
                    reasons.append(dict(arm=arm, before=i, cause=reason, starts=num))
            assert len(first) == n-after+reasons_here.get("pass", 0)
        for name, use in (("all", np.ones_like(landed)), ("first_secure", landed)):
            arrive = {m: array(m, "arrive") for m in CONDITIONS}
            clean = {m: (array(m, "prefix") >= 2).astype(int) for m in CONDITIONS if m not in GHOST}
            for m in CONDITIONS:
                counts.append(dict(arm=arm, group=name, mode=m, n=int(use.sum()),
                                   arrived=int(arrive[m][use].sum()),
                                   two=int(clean[m][use].sum()) if m in clean else ""))
            for compare, delta in [
                ("arrival_projected_solid", arrive["projected"] - arrive["solid"]),
                ("arrival_empty_projected", arrive["empty"] - arrive["projected"]),
                ("arrival_empty_solid", arrive["empty"] - arrive["solid"]),
                ("two_low_high_truth", clean["12-12"] - clean["32-32"]),
                ("two_low_high_read12", clean["12-12"] - clean["32-12"]),
                ("two_low_high_read32", clean["12-32"] - clean["32-32"]),
                ("two_accurate_inverted", (clean["12-12"] + clean["32-32"] -
                                          clean["12-32"] - clean["32-12"]) / 2)]:
                terms = [r[mask].mean() for r, mask in zip(delta, use) if mask.any()]
                effects.append(dict(arm=arm, group=name, effect=compare, seeds=len(terms),
                                    pooled=delta[use].mean(), **estimate(terms)))
            for m in ("empty", "projected"):
                a, b = arrive["solid"].astype(bool), arrive[m].astype(bool)
                shifts.append(dict(arm=arm, group=name, variant=m,
                                   both=int((use & a & b).sum()), gained=int((use & ~a & b).sum()),
                                   lost=int((use & a & ~b).sum()), neither=int((use & ~a & ~b).sum())))
        for passed in (0, 1):
            indices = np.flatnonzero((landed & ((pref >= 2) == passed)).ravel())
            group = [official[j] for j in indices]
            for field in ("cue_speed", "cue_height", "cue_tilt"):
                col = np.array([float(r[field]) for r in group])
                if field == "cue_tilt":
                    col = abs(col)
                entries.append(dict(arm=arm, two=passed, measure=field, n=len(group),
                                    q25=np.quantile(col,.25), median=np.median(col), q75=np.quantile(col,.75)))
    for key, rows in [("effects", effects), ("counts", counts), ("failures", reasons),
                      ("funnel", stages), ("entry", entries), ("switches", shifts)]:
        save(out / (key + ".csv"), rows)


def verify(folder):
    data = read(folder)
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        summarize(data, out)
        for f in out.iterdir():
            assert sha(f) == sha(folder / f.name)
    print(f"Verified {len(data)} original starts and {len(data) * len(CONDITIONS)} outcomes")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--pack", type=Path, help="Complete directory from memory.crossing")
    a = p.parse_args()
    if a.pack:
        pack(a.pack, a.folder)
        summarize(read(a.folder), a.folder)
    verify(a.folder)
