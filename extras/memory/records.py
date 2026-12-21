"""Check the full training record and build a small, reviewable development release."""
from argparse import ArgumentParser
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np

from academy.analysis import save
from academy.environment import LESSONS
from academy.train import SLOT, BATCH, sha
from memory import grade, restart, study, train
from memory.pilots import rows

BASE = Path(__file__).parent / "evidence" / "study"
SETTINGS = study.arms(30.)
SLOTS = train.SLOTS
SEEDS = study.SEEDS


def combine(paths, dest):
    """Preserve row order and original decimal strings. Refuse mismatched headers."""
    header = None
    with dest.open("xb") as fd, gzip.GzipFile(fileobj=fd, filename="", mode="wb", mtime=0) as out:
        for path in paths:
            with path.open("rb") as fp:
                first = fp.readline()
                if not header:
                    header = first
                    out.write(first)
                assert first == header
                body = fp.read()
                assert body.endswith(b"\n")
                out.write(body)


def costs(folder, seed, arm, record):
    stats = rows(folder / "progress.csv")
    log = {}
    for term in ("episodes", "falls", "hits"):
        log[term] = sum(int(r[term]) for r in stats)
    for key in ("reward", "std", "saturation", "policy", "value", "kl", "clip", "norm", "anchor"):
        x = np.asarray([float(r[key]) for r in stats])
        assert np.isfinite(x).all()
        log[key] = x.mean()
        log["last_" + key] = x[-train.UPDATES:].mean()
    return dict(seed=seed, arm=arm, weight=SETTINGS[arm], **record["decision_counts"],
                **{k: record[k] for k in ("seconds", "cpu", "optimizer_steps", "teacher_seconds",
                                          "reads", "draws", "bank", "teacher", "setup", "log")},
                **{f"at_{n}": record["marks"][str(n)] for n in (0, 9, 12, 192, 384)}, **log)


def interrupted(root, study_root):
    # A terminated process can have unsaved minibatches. Charge a lower bound.
    history = []
    for folder in sorted(root.glob("interruption-*")):
        for path in sorted(folder.glob("*/setup.json")):
            old = path.parent
            match = study_root / old.name
            assert path.read_bytes() == (match / path.name).read_bytes()
            files = sorted(old.glob("*.pt"))
            assert all(sha(f) == sha(match / f.name) for f in files)
            previous = rows(old / "progress.csv")
            current = rows(match / "progress.csv")
            assert 0 < len(previous) < len(current)
            for a, b in zip(previous, current):
                del a["seconds"], b["seconds"]
                assert a == b
            history.append(dict(batch=folder.name, student=old.name, updates=len(previous),
                                at_least=len(previous)*BATCH, files=len(files),
                                setup=sha(path), log=sha(old / "progress.csv")))
    return history


def pack(root, dest, grades):
    source = root / "study"
    again = root / "restarts"
    dest.mkdir(parents=True, exist_ok=False)
    receipts, follow, initial = [], [], []
    for s in SEEDS:
        complete = grade.check(source, SETTINGS, s, SLOTS)
        for a, record in complete.items():
            folder = source / f"{a}-{s}"
            receipts.append(costs(folder, s, a, record))
            initial.append(dict(seed=s, arm=a, marks=record["marks"]))
        records, _ = restart.audit(source, again, s)
        for r in records:
            assert r["settings"] == train.model_kwargs(790000+s)[0]
            record = {k: v for k, v in r.items() if k not in ("marks", "settings")}
            follow.append(dict(**record, **{f"at_{k}": v for k, v in r["marks"].items()}))
        print("Verified fit and transfer records", s, flush=True)
    save(dest / "ledger.csv", receipts)
    save(dest / "restart-ledger.csv", follow)
    history = interrupted(root, source)
    if history:
        save(dest / "interrupted.csv", history)
    (dest / "marks.json").write_text(json.dumps(initial, indent=2) + "\n")
    combine((grades / f"{s}.csv" for s in SEEDS), dest / "exams.csv.gz")
    combine((grades / f"{s}-drift.csv" for s in SEEDS), dest / "drift.csv.gz")
    combine((again / f"{s}.csv" for s in SEEDS), dest / "restarts.csv.gz")
    with (dest / "receipt.json").open("x") as f:
        json.dump(dict(inputs={p.name: sha(p) for p in sorted(dest.iterdir()) if p.suffix != ".json"
                               or p.name == "marks.json"},
                       methods={p.name: sha(p) for p in (Path(restart.__file__), Path(study.__file__),
                                Path(grade.__file__), train.HOME / "environment.py", train.HOME / "exam.py",
                                train.HOME / "examine.py", train.HOME / "timetable.py")},
                       learner=sha(Path(train.__file__)), original=sha(train.HOME / "train.py"),
                       xml=sha(train.WALK_XML)), f, indent=2)
        f.write("\n")


def verify(folder):
    stamps = json.loads((folder / "receipt.json").read_text())
    for name, h in stamps["inputs"].items():
        assert Path(name).name == name and h == sha(folder / name)
    assert stamps["xml"] == sha(train.WALK_XML) and stamps["original"] == sha(train.HOME / "train.py")
    assert stamps["learner"] == sha(Path(train.__file__))
    for name, h in stamps["methods"].items():
        assert Path(name).name == name
        p = Path(__file__).parent if name in ("grade.py", "study.py", "restart.py") else train.HOME
        assert h == sha(p / name)
    main = rows(folder / "ledger.csv")
    rest = rows(folder / "restart-ledger.csv")
    assert [(int(r["seed"]), r["arm"]) for r in main] == [(s, a) for s in SEEDS for a in SETTINGS]
    assert [(int(r["seed"]), r["arm"]) for r in rest] == [(s, a) for s in SEEDS for a in restart.CAST]
    items = json.loads((folder / "marks.json").read_text())
    marks = {(r["seed"], r["arm"]): r["marks"] for r in items}
    assert len(marks) == len(items) == len(main)
    for s in SEEDS:
        paired = {r["arm"]: r for r in main if int(r["seed"]) == s}
        initial = paired["plain"]
        doses = Counter(train.curriculum("plain", s)[0])
        for a, r in paired.items():
            for k in ("at_0", "at_9", "draws", "reads", "optimizer_steps"):
                assert r[k] == initial[k]
            if a in ("coach", "recent"):
                for k in ("at_12", "bank", "teacher"):
                    assert r[k] == initial[k]
            order, checkpoints = train.curriculum(a, s)
            assert set(map(int, marks[s, a])) == checkpoints | {0, 60, SLOTS}
            for n in (0, 9, 12, 192, 384):
                assert marks[s, a][str(n)] == r[f"at_{n}"]
            assert Counter(order) == doses
            assert all(int(r[k]) == doses[k]*SLOT for k in LESSONS)
            assert float(r["weight"]) == SETTINGS[a]
            assert int(r["optimizer_steps"]) == SLOTS * train.UPDATES * train.STEPS
            assert int(r["reads"]) == (SLOTS-12)*train.UPDATES*train.STEPS*train.REMIND
            assert 0 <= float(r["saturation"]) <= 1 and float(r["std"]) > 0
        follow = [r for r in rest if int(r["seed"]) == s]
        assert len({r["other"] for r in follow}) == len({r["rng"] for r in follow}) == 1
        for r in follow:
            a = r["arm"]
            slot = 0 if a == "fresh" else restart.SOURCE
            ref = "plain" if a == "fresh" else a
            assert r["source"] == paired[ref][f"at_{slot}"]
            assert int(r["prep"]) == slot*SLOT and int(r["extra"]) == restart.STAGES[-1]*SLOT
            assert int(r["previous_race"]) == train.curriculum(ref, s)[0][:slot].count("race")*SLOT
            assert r["code"] == sha(Path(restart.__file__))
    print(len(main), "graduates", len(main)*SLOTS*SLOT, "actions",
          len(rest), "restarts", sum(int(r["extra"]) for r in rest), "actions")
    return marks


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--out", type=Path, default=BASE)
    p.add_argument("--pack", type=Path)
    p.add_argument("--grades", type=Path)
    a = p.parse_args()
    if a.pack:
        pack(a.pack, a.out, a.grades or a.pack / "study/grades")
    verify(a.out)
