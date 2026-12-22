"""Seed-paired analyses of behavioural retention and separately restarted learners."""
from argparse import ArgumentParser
import csv
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from academy.analysis import crossed, duet, estimate, holm, report, retention, save, sign_p
from academy.environment import EXAMS, STILL, profile, pulse
from academy.tables import TYPE, SKILLS, STATUS, SAFETY
from memory import records, restart, study
from memory.study import ARMS, SEEDS, CURVE, PROBE, RESTART

PRIMARY = ("plain", "recent", "review", "late")


def main_keys(seeds=SEEDS):
    for seed in seeds:
        for a in ARMS:
            for (slot, t), keys in sorted(study.menu(a, seed).items()):
                yield (seed, a, slot//3, t), keys


def restart_keys(seeds=SEEDS):
    for s in seeds:
        for a in restart.CAST:
            for slot in restart.STAGES:
                yield (s, a, slot, "race"), RESTART


def parse(row, expected, is_restart, names=restart.CAST):
    s, a, u, t, k = expected
    assert (int(row["seed"]), row["arm"], int(row["slot" if is_restart else "unit"]),
            row["skill"], int(row["key"])) == expected
    valid = int(row["success"])
    assert valid == (row["status"] == "pass")
    stop, hit, fall, rest = map(int, (row["stop"], row["hit"], row["fall"], row["rest"]))
    assert 0 < stop <= 4*profile(t)[0] and -1 <= hit <= stop and fall in (-1, stop)
    assert not valid or hit == fall == -1
    assert int(row["exposed"]) == (t == "recover" and stop > pulse(k)[0]*4)
    if t in STILL:
        assert rest == all(row[x] == "1" for x in ("zone", "slow", "steady"))
        assert valid == (rest and (t != "up" or row["jumps"] == "1"))
        assert (fall < 0) == bool(row["zone"])
    elif t == "run":
        x = float(row["metres"])
        assert abs(x-16.) <= 1e-5 or valid == (x >= 16. and fall < 0)
        assert 0 <= int(row["late"]) <= int(row["leads"])
    else:
        assert 0 <= int(row["prefix"]) <= int(row["jumps"]) <= 3
        assert valid == bool(row["finish"])
        assert not valid or (int(row["finish"]) == stop and int(row["prefix"]) == 3)
        assert valid or int(row["prefix"]) != 3 or fall >= 0 or float(row["metres"]) <= 24.00001
    sweep = row.get("sweep", "")
    assert bool(sweep) == (t == "race" and u == 128 and valid)
    assert not row.get("audit")
    custom = dict(seed=s, arm=names.index(a), unit=u, skill=SKILLS.index(t), key=k,
                  status=STATUS.index(row["status"]), sweep=SAFETY.index(sweep))
    values = []
    for col in TYPE.names:
        if col in custom:
            values.append(custom[col])
        elif TYPE[col].kind == "f":
            values.append(float(row[col]) if row.get(col) else np.nan)
        else:
            values.append(int(row[col]) if row.get(col) else -1)
    return tuple(values)


def blocks(path, is_restart=False, seeds=SEEDS):
    cells = {}
    groups = restart_keys if is_restart else main_keys
    with gzip.open(path, "rt") as f:
        rows = csv.DictReader(f)
        for tag, keys in groups(seeds):
            assert tag not in cells
            block = np.array([parse(next(rows), (*tag, k), is_restart) for k in keys], dtype=TYPE)
            assert np.array_equal(block["key"], keys)
            cells[tag] = block
        assert next(rows, None) is None
    return cells


def compare(delta):
    assert delta.shape == (len(SEEDS), len(PROBE))
    change = delta.mean(axis=1)
    left, right = np.quantile(crossed(delta, draws=16000), [.00625, .99375])
    return dict(**estimate(change, .9875), cross_lower=left, cross_upper=right, sign_p=sign_p(change))


def primary(balance):
    rows = []
    for ref in PRIMARY:
        change = balance["coach"].astype(float) - balance[ref]
        assert np.isin(change, (-1., 0., 1.)).all()
        rows.append(dict(arm="coach", reference=ref, **compare(change)))
    for row, p in zip(rows, holm([r["sign_p"] for r in rows])):
        row["holm"] = p
        row["direction"] = ("higher" if p < .05 and min(row["lower"], row["cross_lower"]) > 0 else
                            "lower" if p < .05 and max(row["upper"], row["cross_upper"]) < 0 else
                            "inconclusive")
    return rows


def joint(stand, run):
    """Same initial body, different requests. All paired attempts count."""
    assert np.array_equal(stand["key"], run["key"])
    stay = stand["success"].astype(bool)
    go = run["success"].astype(bool)
    active = (run["leads"] >= 6) & (run["late"] >= 1)
    return dict(both=(stay & go).sum(), both_active=(stay & go & active).sum(),
                stay_only=(stay & ~go).sum(), go_only=(~stay & go).sum(), neither=(~stay & ~go).sum())


def transfer_curve(y):
    assert y.shape[-1] == len(restart.STAGES)
    return np.trapezoid(y, x=np.asarray(restart.STAGES), axis=-1) / restart.STAGES[-1]


def results(final, again):
    cells, loss, transfer, pairs, command = [], [], [], [], []
    for (s, a, u, t), block in final.items():
        cells.append(dict(seed=s, arm=a, unit=u, skill=t, **report(block)))
    for s in SEEDS:
        for a in ARMS:
            for t, u in study.boundary(a).items():
                first, last = (final[s, a, day, t] for day in (u, 128))
                assert np.array_equal(first["key"], last["key"])
                outcomes = report(last)
                loss.append(dict(seed=s, arm=a, skill=t, boundary=u,
                                 **retention(first["success"].mean(), last["success"].mean()),
                                 final_fell=outcomes["fell"], outside=outcomes["outside"],
                                 unsteady=outcomes["unsteady"]))
            for u in CURVE:
                command.append(dict(seed=s, arm=a, unit=u, n=len(PROBE),
                                    **joint(final[s, a, u, "stand"], final[s, a, u, "run"])))
            if a != "coach":
                pairs.append(dict(seed=s, arm="coach", reference=a,
                                  **duet(final[s, "coach", 128, "race"], final[s, a, 128, "race"])))
        for a in restart.CAST:
            phases = [again[s, a, slot, "race"] for slot in restart.STAGES]
            table = {}
            for k in ("success", "prefix"):
                y = np.asarray([b[k].mean() for b in phases])
                table.update({f"{k}_{m}": v for m, v in zip(restart.STAGES, y)})
                table[k+"_area"] = transfer_curve(y)
            transfer.append(dict(seed=s, arm=a, **table))
    return cells, loss, command, pairs, transfer


def scores(table, k):
    return np.array([r[k] for r in table], dtype=float)


def tabulate(final, again):
    cells, loss, command, pairs, transfer = results(final, again)
    values, restart_values = {}, {}
    summary, changes, learning = [], [], []
    def matrix(a, t, k="success", u=128):
        return np.stack([final[s, a, u, t][k] for s in SEEDS]).astype(float)
    balance = {a: matrix(a, "stand") for a in ARMS}
    for a in ARMS:
        scored = {}
        for t in (*EXAMS, "tour"):
            y = matrix(a, t)
            scored[t] = y.mean(axis=1)
            summary.append(dict(arm=a, skill=t, trials=y.size, passed=int(y.sum()),
                                students_passing=int((y.sum(axis=1) > 0).sum()),
                                **estimate(scored[t]), median=np.median(scored[t])))
        scored["breadth"] = np.mean([scored[t] for t in EXAMS[:-1]], axis=0)
        scored["prefix"] = matrix(a, "race", "prefix").mean(axis=1)
        scored["hit"] = (matrix(a, "race", "hit") >= 0).mean(axis=1)
        scored["fell"] = (matrix(a, "race", "fall") >= 0).mean(axis=1)
        scored["acquired"] = scores([r for r in loss if r["arm"] == a and r["skill"] == "stand"],
                                    "acquired")
        scored["severe"] = scores([r for r in loss if r["arm"] == a and r["skill"] == "stand"], "severe")
        scored["run_at_28"] = matrix(a, "run", u=28).mean(axis=1)
        for k in ("both", "both_active"):
            scored[k] = scores([r for r in command if r["arm"] == a and r["unit"] == 128], k)/len(PROBE)
        values[a] = scored
    for a in restart.CAST:
        group = [r for r in transfer if r["arm"] == a]
        assert tuple(r["seed"] for r in group) == SEEDS
        age = {k: scores(group, k) for k in group[0] if k not in ("arm", "seed")}
        restart_values[a] = age
        learning.append(dict(arm=a, **{k: v.mean() for k, v in age.items()}))
    for label, mapping, left, right in (("graduation", values, ["coach"], PRIMARY),
                                        ("transfer", restart_values, ["coach"], (*PRIMARY, "fresh")),
                                        ("transfer", restart_values, PRIMARY, ["fresh"])):
        for a in left:
            for ref in right:
                for k, x in mapping[a].items():
                    if label == "graduation" and k == "stand":
                        continue
                    changes.append(dict(test=label, arm=a, reference=ref, metric=k,
                                        **estimate(x - mapping[ref][k])))
    return dict(primary=primary(balance), final=summary, cells=cells, retention=loss, commands=command,
                head_to_head=pairs, restart_cells=transfer, learning=learning, secondary=changes)


def analyze(folder, target):
    records.verify(folder)
    exam = blocks(folder / "exams.csv.gz")
    follow = blocks(folder / "restarts.csv.gz", True)
    tables = tabulate(exam, follow)
    dest = target or folder / "summary"
    if target:
        dest.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory() as td:
        for label, rows in tables.items():
            path = Path(td) / (label + ".csv")
            save(path, rows)
            out = dest / path.name
            if target:
                out.write_bytes(path.read_bytes())
            assert path.read_bytes() == out.read_bytes(), label
    for r in tables["primary"]:
        print(r["reference"], r["direction"], np.round([100*r[k] for k in
              ("estimate", "lower", "upper", "cross_lower", "cross_upper")], 2), "Holm", r["holm"])
    print(sum(map(len, exam.values())), "scheduled exams", sum(map(len, follow.values())), "restart trials")


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--folder", type=Path, default=records.BASE)
    p.add_argument("--write", type=Path, help="Write new results. Omit for exact comparison.")
    a = p.parse_args()
    analyze(a.folder, a.write)
