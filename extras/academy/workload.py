"""Read the two concurrent training ledgers without reading any exam outcome.

Setup and completion times are specific to the original disk. Published times
are relative seconds. A copied training folder can have different mtimes.
"""

from argparse import ArgumentParser
from bisect import bisect_right
from collections import Counter
import csv
import hashlib
from itertools import pairwise
import json
from pathlib import Path

HOME = Path(__file__).resolve().parent
OUT = HOME.parent / "results/academy"
STUDIES = {"confirm": 112, "sensitivity": 28}
BATCH = 2048


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def backup(archive):
    """Compare every saved line and snapshot with the new attempt, ignoring elapsed time."""
    reports = []
    for path in sorted(archive.glob("*/progress.csv")):
        student = path.parent.name
        resumed = OUT / "confirm" / student
        with path.open() as previous, (resumed / "progress.csv").open() as current:
            original, repeat = csv.DictReader(previous), csv.DictReader(current)
            h = hashlib.sha256()
            n = 0
            for n, line in enumerate(original, 1):
                other = next(repeat)
                for row in (line, other):
                    row.pop("wall")
                assert int(line["update"]) == n and int(line["steps"]) == n * BATCH and line == other
                h.update((json.dumps(line, sort_keys=True) + "\n").encode())
        saved = {}
        for f in sorted(path.parent.glob("*.pt")):
            saved[f.stem] = sha(f)
            assert saved[f.stem] == sha(resumed / f.name)
        reports.append(
            dict(
                student=student,
                updates=n,
                decisions=n * BATCH,
                rows_sha256=h.hexdigest(),
                policies=saved,
            )
        )
    assert reports and len({p["student"] for p in reports}) == len(reports)
    return reports


def timing(folder, student):
    """Anchor the monotonic update clock to one flush. Keep complete CSV lines only."""
    with student.open("rb") as f:
        # Read a stable byte range in case another slot flushes while reading.
        now = student.stat()
        raw = f.read(now.st_size)
    rows = raw.split(b"\n")[1:-1]
    if not rows:
        return None
    elapsed = [float(r.split(b",", 3)[2]) for r in rows]
    assert all(x < y for x, y in pairwise(elapsed))
    assert int(rows[-1].split(b",")[1]) == BATCH * len(rows)
    start = now.st_mtime - elapsed[-1]
    stop = now.st_mtime
    folder_path = student.parent
    done = folder_path / "complete.json"
    if done.is_file() and len(rows) == 6144:
        status = json.loads(done.read_text())
        stop = done.stat().st_mtime
        duration = status["wall"]
        start = stop - duration
        assert sum(status["decisions"].values()) == len(rows) * BATCH
        assert 0 <= duration - elapsed[-1] < 20
    assert abs(start - (folder_path / "setup.json").stat().st_mtime) < 30, (
        "Use original training mtimes"
    )
    item = dict(
        group=folder,
        student=folder_path.name,
        decisions=len(rows) * BATCH,
        begin=start,
        end=stop,
        complete=int(done.is_file() and len(rows) == 6144),
    )
    return item, [start + t for t in elapsed]


def totals(runs):
    n = 0
    peak = 0
    occupied = Counter()
    clock = None
    for point, change in sorted((r[k], d) for r in runs for k, d in (("begin", 1), ("end", -1))):
        if clock is not None:
            occupied[n] += point - clock
        n += change
        peak = max(n, peak)
        assert n >= 0
        clock = point
    assert n == 0
    seconds = clock - min(r["begin"] for r in runs)
    fits = sum(r["end"] - r["begin"] for r in runs)
    steps = sum(r["decisions"] for r in runs)
    assert abs(sum(occupied.values()) - seconds) < 0.001
    assert abs(sum(k * v for k, v in occupied.items()) - fits) < 0.001
    # At handoff, a millisecond of mtime skew can make a worker appear to train
    # its successor before it finishes its previous job. For each start, count
    # intervals covering the *entire* next second. The maximum must occur at
    # some start. Preserve instantaneous overlap separately for clock audits.
    sustained = max(
        sum(r["begin"] <= start and r["end"] - start >= 1.0 - 1e-9 for r in runs)
        for start in (item["begin"] for item in runs)
    )
    return dict(
        decisions=steps,
        wall_s=round(seconds, 3),
        fit_hours=round(fits / 3600, 3),
        fits_mean=round(fits / seconds, 3),
        peak_1s=sustained,
        instantaneous_overlap=peak,
        above_peak_1s_duration_s=round(sum(t for k, t in occupied.items() if k > sustained), 3),
        decisions_s=round(steps / seconds, 1),
        at_least_20_s=round(sum(t for k, t in occupied.items() if k >= 20), 3),
    )


def check(doc, folder):
    jobs = doc["jobs"]
    for name, m in STUDIES.items():
        with (folder / (name + "-ledger.csv")).open() as f:
            records = {f"{r['arm']}-{r['seed']}": r for r in csv.DictReader(f)}
        team = [q for q in jobs if q["group"] == name]
        assert len(team) == len(records) == m
        for q in team:
            row = records.pop(q["student"])
            assert q["complete"] and q["decisions"] == int(row["decisions"])
            assert abs((q["end"] - q["begin"]) - float(row["seconds"])) < 0.002
        assert doc[name] == totals(team)
    assert totals(jobs) == doc["combined"]


def sample(out, archive):
    records = []
    updates = []
    for name in STUDIES:
        for f in sorted((OUT / name).glob("*/progress.csv")):
            data = timing(name, f)
            if data:
                item, times = data
                records.append(item)
                updates.extend(times)
    if not records:
        raise SystemExit("No flushed updates")
    t0 = min(r["begin"] for r in records)
    for r in records:
        for k in ("begin", "end"):
            r[k] = round(r[k] - t0, 3)
    doc = {"jobs": records}
    for k in (*STUDIES, "combined"):
        group = [r for r in records if r["group"] == k or k == "combined"]
        if group:
            doc[k] = totals(group)
            print(k, doc[k])
    if archive:
        doc["interrupted"] = backup(archive)
        print(
            "Reintegrated previous prefix",
            sum(r["decisions"] for r in doc["interrupted"]),
            "decisions and",
            sum(len(r["policies"]) for r in doc["interrupted"]),
            "weights",
        )
    if out:
        check(doc, OUT)
        with out.open("x") as f:
            json.dump(doc, f, indent=2)
            f.write("\n")
    else:
        updates.sort()
        end = updates[-1] - 45
        span = min(1800.0, end - updates[0])
        if span > 0:
            n = (bisect_right(updates, end) - bisect_right(updates, end - span)) * BATCH
            print(
                "Approx. last",
                round(span, 1),
                "seconds excluding 45 s flush allowance",
                n,
                "decisions,",
                round(n / span, 1),
                "/s",
            )


if __name__ == "__main__":
    args = ArgumentParser(description=__doc__)
    args.add_argument("--archive", type=Path)
    args.add_argument("--out", type=Path)
    args.add_argument("--check", type=Path)
    opt = args.parse_args()
    if opt.check:
        record = json.loads(opt.check.read_text())
        check(record, opt.check.parent)
        print(record["combined"])
    else:
        sample(opt.out, opt.archive)
