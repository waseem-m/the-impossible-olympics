"""Package every short-pilot score and verify it from a clean checkout."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
import csv
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from academy.analysis import save
from academy.train import SLOT, BATCH, sha
from clinic import train, duration, score
from clinic.train import PARENTS, PILOT

BASE = Path(__file__).parent / "evidence"
GROUPS = {"screen": (PILOT, (0, 16, 32)), "duration": (duration.ARMS, duration.MARKS)}


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return list(csv.DictReader(f))


def pack(raw, out, kind):
    arms, marks = GROUPS[kind]
    root = raw / kind
    if kind == "duration":
        duration.verify_prefix(raw / "screen", root)
    grades = root / "grades"
    records = json.loads((grades / "receipts.json").read_text())
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for s in PARENTS:
        audit, jobs = score.jobs(root, "academy", s, arms, marks, score.SCREEN, 620000)
        assert audit == [r for r in records if r["parent"] == s]
        batch = read(grades / f"academy-{s}.csv")
        assert len(batch) == len(jobs)
        rows.extend(batch)
    for file in ("receipts.json", "summary.csv"):
        (out / file).write_bytes((grades / file).read_bytes())
    with TemporaryDirectory() as d:
        tmp = Path(d) / "scores.csv"
        save(tmp, rows)
        (out / "scores.csv.gz").write_bytes(gzip.compress(tmp.read_bytes(), mtime=0))
    save(out / "cost.csv", [dict(arm=r["arm"], parent=r["parent"], actions=r["decisions"],
                                  seconds=r["seconds"], cpu=r["cpu"], updates=r["updates"],
                                  initial=r["weights"]["0"], final=r["weights"][str(marks[-1])])
                            for r in records])


def verify(out, kind):
    arms, marks = GROUPS[kind]
    records = json.loads((out / "receipts.json").read_text())
    cost = read(out / "cost.csv")
    assert len(records) == len(cost) == len(PARENTS) * len(arms)
    for c, r in zip(cost, records):
        assert r["recipe"] == asdict(arms[r["arm"]]) and r["source"] == "academy"
        assert r["code"] == sha(Path(train.__file__)) and r["marks"] == list(marks)
        assert r["settings"]["seed"] == 620000 + r["parent"]
        assert r["decisions"] == marks[-1] * SLOT == int(c["actions"]) == r["updates"] * BATCH
        assert r["weights"][str(marks[-1])] == c["final"] and r["weights"]["0"] == c["initial"]
        assert c["arm"] == r["arm"] and int(c["parent"]) == r["parent"]
        for k in ("seconds", "cpu", "updates"):
            assert float(c[k]) == r[k]
        assert r["xml"] == sha(train.WALK_XML)
        for file, digest in r["originals"].items():
            assert sha(train.HOME / file) == digest
    for s in PARENTS:
        group = [r for r in records if r["parent"] == s]
        assert {r["arm"] for r in group} == set(arms)
        for field in ("critic", "stream", "proof"):
            assert all(r[field] == group[0][field] for r in group)
    rows = read(out / "scores.csv.gz")
    expected = [(p, a, m, k) for p in PARENTS for a, m in
                [("frozen", 0), *((a, m) for a in arms for m in marks[1:])] for k in score.SCREEN]
    seen = [(int(r["parent"]), r["arm"], int(r["slot"]), int(r["key"])) for r in rows]
    assert seen == expected
    for r in rows:
        assert r["skill"] == "race" and r["source"] == "academy"
        good = int(r["success"])
        assert good == (r["status"] == "pass") == (int(r["prefix"]) == 3 and int(r["to24"]) == 1)
        assert len(r["trace"]) == 64
        if good:
            assert r["finish"] == r["stop"] and r["sweep"] and int(r["hit"]) < 0
    sums = score.summary(rows)
    with TemporaryDirectory() as d:
        tmp = Path(d) / "check.csv"
        save(tmp, sums)
        assert tmp.read_bytes() == (out / "summary.csv").read_bytes()
    print(kind, len(rows), "starts", len(records), "fits", sum(r["decisions"] for r in records), "actions")
    for a in ("frozen", *arms):
        x = Counter()
        for r in sums:
            if r["arm"] == a and (not r["slot"] or r["slot"] == marks[-1]):
                x.update({k: r[k] for k in ("passes", "one", "two", "falls", "contacts")})
        print(a, dict(x))
    return records, dict(zip(seen, rows))


def compare(root):
    a, xs = verify(root / "screen", "screen")
    b, ys = verify(root / "duration", "duration")
    for row in b:
        if row["arm"] not in PILOT:
            continue
        (first,) = [r for r in a if (row["parent"], row["arm"]) == (r["parent"], r["arm"])]
        assert first["weights"].items() <= row["weights"].items()
    keys = xs.keys() & ys.keys()
    assert len(keys) == 2 * 7 * len(score.SCREEN)
    assert all(xs[k] == ys[k] for k in keys)
    print(len(keys), "exact trial repetitions including the frozen pair")


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("kind", choices=(*GROUPS, "compare"))
    p.add_argument("--pack", type=Path)
    p.add_argument("--out", type=Path, default=BASE)
    a = p.parse_args()
    if a.kind == "compare":
        assert not a.pack
        compare(a.out)
    else:
        if a.pack:
            pack(a.pack, a.out / a.kind, a.kind)
        verify(a.out / a.kind, a.kind)
