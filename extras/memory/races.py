"""Seven-way finish curves. Keep the two new paired contrasts in a separate family."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from academy.analysis import crossed, duet, estimate, holm, report, save, sign_p
from academy.environment import EXAMS, LESSONS
from academy.tables import TYPE
from academy.train import SLOT, sha
from memory import analysis, baselines, extension, records, restart, study
from memory.baselines import ADDED, AGES
from memory.extension import FIELD, EXAM, OUTPUT, SEEDS, PROBE, RESTART, order, homework
from memory.pilots import rows

UNIT = 3*SLOT


def package(root, dest):
    dest.mkdir(parents=True, exist_ok=False)
    ledger, replays, marks = [], [], []
    for s in SEEDS:
        reports = extension.validate(root, s)
        for a in ADDED:
            r = reports[a]
            path = root / f"field/{a}-{s}"
            log = rows(path / "progress.csv")
            ledger.append(dict(seed=s, arm=a, **r["decision_counts"], initial=r["marks"]["0"],
                               final=r["marks"]["384"], half=r["marks"]["192"],
                               std=np.mean([float(x["std"]) for x in log[-16:]]),
                               saturation=np.mean([float(x["saturation"]) for x in log]),
                               **{k:r[k] for k in ("cpu", "seconds", "reads", "draws", "optimizer_steps",
                                                  "teacher_seconds", "log", "setup")}))
            marks.append(dict(seed=s, arm=a, marks=r["marks"]))
        extra, _ = extension.validate_follow(root, s)
        for r in extra:
            replays.append(dict(**{k:v for k,v in r.items() if k not in ("settings","marks")},
                                **{f"at_{k}":v for k,v in r["marks"].items()}))
    (dest / "marks.json").write_text(json.dumps(marks, indent=2) + "\n")
    save(dest / "ledger.csv", ledger)
    save(dest / "restart-ledger.csv", replays)
    for label, source in (("exams", "extra-grades"), ("restarts", "extra-transfer")):
        records.combine((root / source / f"{s}.csv" for s in SEEDS), dest / (label + ".csv.gz"))
    stamps = dict(files={p.name:sha(p) for p in sorted(dest.iterdir())}, trainer=sha(Path(baselines.__file__)),
                  original=sha(records.BASE / "receipt.json"))
    (dest / "receipt.json").write_text(json.dumps(stamps, indent=2)+"\n")


def check(folder, original):
    records.verify(original)
    lock = json.loads((folder / "receipt.json").read_text())
    assert lock["trainer"] == sha(Path(baselines.__file__))
    assert lock["original"] == sha(original / "receipt.json")
    for file, digest in lock["files"].items():
        assert Path(file).name == file and sha(folder / file) == digest
    first = {int(r["seed"]):r for r in rows(original / "ledger.csv") if r["arm"] == "plain"}
    fresh = {int(r["seed"]):r for r in rows(original / "restart-ledger.csv") if r["arm"] == "fresh"}
    main = rows(folder / "ledger.csv")
    again = rows(folder / "restart-ledger.csv")
    marks = json.loads((folder / "marks.json").read_text())
    assert len(main) == len(again) == len(marks) == 2*len(SEEDS)
    for (s, a), r, f, m in zip([(s, a) for s in SEEDS for a in ADDED], main, again, marks, strict=True):
        assert (int(r["seed"]), r["arm"]) == (int(f["seed"]), f["arm"]) == (m["seed"], m["arm"]) == (s, a)
        ref = first[s]
        assert r["initial"] == ref["at_0"] and r["half"] == f["source"]
        for k in ("draws", "reads", "optimizer_steps"):
            assert r[k] == ref[k]
        for k in ("other", "rng", "prep", "extra"):
            assert (f[k] == fresh[s][k] if k != "prep" else int(f[k]) == 64*UNIT)
        assert int(f["previous_race"]) == (64*UNIT if a == "direct" else 0)
        assert all(int(r[k]) == order(a,s).count(k)*SLOT for k in LESSONS)
        assert {str(3*u) for u in AGES} == set(m["marks"])
        assert [r[k] for k in ("initial", "half", "final")] == [m["marks"][k] for k in ("0", "192", "384")]
    print(len(main), "extra graduates", len(main)*128*UNIT, "decisions and", len(again), "extra restarts")


def expand(folder, original):
    exam = analysis.blocks(original / "exams.csv.gz")
    follow = analysis.blocks(original / "restarts.csv.gz", True)
    with gzip.open(folder / "exams.csv.gz", "rt") as f:
        it = csv.DictReader(f)
        for s in SEEDS:
            for a in FIELD:
                for (slot, t), keys in sorted(homework(a, s).items()):
                    tag = s, a, slot//3, t
                    assert tag not in exam
                    exam[tag] = np.asarray([analysis.parse(next(it), (*tag, k), False, FIELD)
                                            for k in keys], dtype=TYPE)
        assert next(it, None) is None
    with gzip.open(folder / "restarts.csv.gz", "rt") as f:
        it = csv.DictReader(f)
        for s in SEEDS:
            for a in ADDED:
                for m in restart.STAGES:
                    tag = s, a, m, "race"
                    assert tag not in follow
                    follow[tag] = np.asarray([analysis.parse(next(it), (*tag, k), True, (*restart.CAST, *ADDED))
                                              for k in RESTART], dtype=TYPE)
        assert next(it, None) is None
    return exam, follow


def milestones(y):
    """The spacing of checks is irregular. Leave right-censored milestones blank."""
    y = np.asarray(y, dtype=float)
    assert y.shape == (len(AGES),) and np.all((y>=0.) & (y<=1.))
    first = np.flatnonzero(y>0)
    repeated = np.flatnonzero((y[:-1]>=.25) & (y[1:]>=.25)) + 1
    return dict(first=UNIT*AGES[first[0]] if len(first) else None,
                sustained=UNIT*AGES[repeated[0]] if len(repeated) else None)


def area(y):
    assert len(y) == len(AGES)
    return np.trapezoid(y, x=np.asarray(AGES)) / 128.


def contrasts(final):
    rows = []
    for ref in ADDED:
        assert final[ref].shape == final["coach"].shape == (len(SEEDS), len(EXAM))
        gap = final["coach"].astype(float) - final[ref]
        x = gap.mean(axis=1)
        low, high = np.quantile(crossed(gap, draws=16000), [.0125,.9875])
        rows.append(dict(arm="coach", reference=ref, **estimate(x, .975),
                         cross_lower=low, cross_upper=high, sign_p=sign_p(x)))
    for row, p in zip(rows, holm([r["sign_p"] for r in rows])):
        row["holm"] = p
        row["direction"] = ("higher" if p < .05 and min(row["lower"], row["cross_lower"]) > 0 else
                            "lower" if p < .05 and max(row["upper"], row["cross_upper"]) < 0 else
                            "inconclusive")
    return rows


def compute(exam, again):
    curves, individual, transfers, heats, finals, endpoints = [], [], [], [], [], []
    scores, matrix = {}, {}
    for a in FIELD:
        for s in SEEDS:
            schedule = order(a, s)
            y, p = [], []
            for u in AGES:
                b = exam[s, a, u, "race"][:len(PROBE)]
                assert np.array_equal(b["key"], PROBE)
                y.append(b["success"].mean())
                p.append(b["prefix"].mean())
                curves.append(dict(seed=s, arm=a, unit=u, steps=u*UNIT,
                                   race_steps=schedule[:3*u].count("race")*SLOT, n=len(PROBE),
                                   legal=int(b["success"].sum()), success=y[-1], prefix=p[-1],
                                   fall=(b["fall"]>=0).mean(), hit=(b["hit"]>=0).mean()))
            b = exam[s, a, 128, "race"]
            assert np.array_equal(b["key"], EXAM)
            assert b["success"][:len(PROBE)].mean() == y[-1]
            for t in (*EXAMS,"tour"):
                endpoints.append(dict(arm=a, seed=s, skill=t, **report(exam[s, a, 128, t])))
            at64 = exam[s,"direct",64,"race"] if a == "direct" else b
            assert np.array_equal(at64["key"], EXAM)
            if a != "coach":
                heats.append(dict(seed=s, arm="coach", reference=a,
                                  **duet(exam[s,"coach",128,"race"], b)))
            speed = 24./(.002*b["stop"][b["success"]>0])
            individual.append(dict(arm=a, seed=s, final=b["success"].mean(), prefix=b["prefix"].mean(),
                                   hit=(b["hit"]>=0).mean(), fell=(b["fall"]>=0).mean(),
                                   by8=((b["success"]>0)&(b["stop"]<=4000)).mean(),
                                   speed=speed.mean() if len(speed) else None, same_dose=at64["success"].mean(),
                                   success_area=area(y), prefix_area=area(p), **milestones(y)))
        block = [r for r in individual if r["arm"]==a]
        scores[a] = {k:analysis.scores(block, k) for k in
                     ("final","prefix","hit","fell","by8","same_dose","success_area","prefix_area")}
        matrix[a] = np.array([exam[s,a,128,"race"]["success"] for s in SEEDS])
        times = np.concatenate([exam[s,a,128,"race"]["stop"] for s in SEEDS])[matrix[a].ravel()>0]*.002
        finals.append(dict(arm=a, n=matrix[a].size, passes=int(matrix[a].sum()),
                           students=int((matrix[a].sum(axis=1)>0).sum()), **estimate(scores[a]["final"]),
                           **{k:v.mean() for k,v in scores[a].items() if k!="final"},
                           ever=sum(r["first"] is not None for r in block),
                           sustained=sum(r["sustained"] is not None for r in block),
                           legal_seconds=times.mean() if len(times) else None,
                           legal_speed=(24./times).mean() if len(times) else None))
    # The actor is identical at unit zero. The direct competitor is evaluated at two ages.
    for s in SEEDS:
        for a in FIELD:
            for key in ("success","prefix","stop","fall","hit","metres","status"):
                np.testing.assert_array_equal(exam[s,a,0,"race"][key], exam[s,"plain",0,"race"][key])
    secondary, average = [], []
    for ref in FIELD:
        if ref != "coach":
            for k, x in scores["coach"].items():
                if ref in ADDED and k == "final":
                    continue
                secondary.append(dict(test=k, arm="coach", reference=ref, **estimate(x - scores[ref][k])))
        for u in AGES:
            part = [r for r in curves if r["arm"]==ref and r["unit"]==u]
            assert [r["seed"] for r in part] == list(SEEDS)
            for metric in ("success","prefix","hit","fall"):
                average.append(dict(arm=ref, unit=u, steps=u*UNIT, metric=metric,
                                    **estimate(analysis.scores(part, metric))))
    for a in (*FIELD, "fresh"):
        for s in SEEDS:
            phases = [again[s, a, m, "race"] for m in restart.STAGES]
            row = dict(seed=s, arm=a)
            for k in ("success","prefix"):
                vals = np.array([b[k].mean() for b in phases])
                row.update({f"{k}_{m}": v for m, v in zip(restart.STAGES, vals)})
                row[k+"_area"] = analysis.transfer_curve(vals)
            transfers.append(row)
    for a in ADDED:
        for k in ("success_area","prefix_area","success_48","prefix_48"):
            x, y = (analysis.scores([r for r in transfers if r["arm"]==label],k) for label in ("coach", a))
            secondary.append(dict(test="restart_"+k, arm="coach", reference=a, **estimate(x-y)))
    return dict(contrasts=contrasts(matrix), endpoints=endpoints, curves=curves, averages=average,
                paired=heats, seeds=individual, final=finals, transfer=transfers, secondary=secondary)


def run(folder, original, dest):
    check(folder, original)
    tables = compute(*expand(folder, original))
    if dest:
        dest.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory() as td:
        for label, table in tables.items():
            path = Path(td) / (label + ".csv")
            save(path, table)
            result = (dest or folder / "summary") / path.name
            if dest:
                result.write_bytes(path.read_bytes())
            assert path.read_bytes() == result.read_bytes(), label
    for r in tables["contrasts"]:
        print(r["reference"], r["direction"], r["estimate"], r["holm"])
    for r in tables["final"]:
        print(r["arm"], r["passes"], "/", r["n"], "area", r["success_area"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pack", type=Path)
    p.add_argument("--original", type=Path, default=records.BASE)
    p.add_argument("--folder", type=Path, default=OUTPUT)
    p.add_argument("--write", type=Path)
    a = p.parse_args()
    if a.pack:
        package(a.pack, a.folder)
    run(a.folder, a.original, a.write)
