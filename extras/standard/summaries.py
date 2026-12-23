"""Independent selection audit and descriptive reductions for the public edition."""

from collections import Counter, defaultdict
from itertools import groupby
import numpy as np

from . import analysis as a, courses as c
from .files import SLOT, table
from .statistics import effects, duel


def grid(rows):
    """Derive admissible roles without importing the score-producing program."""
    g = rows[0]["group"]
    by = {int(r["mark"]): r for r in rows}
    assert len(by) == len(rows)
    if any(int(r["searchable"]) for r in rows):
        assert all(int(r["searchable"]) for r in rows)
    else:
        assert len(rows) == 1
        return {"last": rows}, {}
    fixed = {"last": rows[-1:]}
    if g in ("academy", "memory", "double", "spring"):
        assert all(int(r["decisions"]) == int(r["mark"]) * SLOT for r in rows)
        assert list(by) == list(
            c.DOUBLE if g == "double" else (*c.GRID, *(c.EXTRA if g == "spring" else ()))
        )
        fixed["matched"] = [by[384]]
        search = {"best9": [by[k] for k in range(0, 385, 48)]}
        if g == "double":
            search["best2x"] = rows
        else:
            search["best"] = [by[k] for k in range(0, 385, 24)]
        if g == "spring":
            fixed["early"] = [by[424]]
            search["extended"] = rows
    else:
        assert list(by) in ([0, 1], [0, 16, 32], [0, 4, 8, 16, 32])
        fixed["parent"] = rows[:1]
        search = {"best": rows}
        if len(rows) == 5:
            search["shared3"] = [by[k] for k in (0, 16, 32)]
    return fixed, search


def verify_selection(inventory, roles, curves, validation):
    chosen = {(r["run"], r["role"]): r for r in roles}
    measured = {(r["run"], r["series"]): r for r in curves}
    assert len(chosen) == len(roles) and len(measured) == len(curves)
    for run, items in groupby(
        sorted(inventory, key=lambda r: (r["run"], int(r["decisions"]))), key=lambda r: r["run"]
    ):
        rows = list(items)
        assert all(int(r["decisions"]) == int(r["parent"]) + int(r["additional"]) for r in rows)
        endpoints, searches = grid(rows)
        for k, candidates in searches.items():

            def value(r):
                return sum(validation[r["actor"]])

            # Different implementation of the fixed tie break and of normalized area.
            winner = min(candidates, key=lambda r: (-value(r), int(r["decisions"])))
            endpoints[k] = [winner]
            v = measured.pop((run, k))
            assert all(
                int(v[key]) == count
                for key, count in {
                    "chances": len(candidates),
                    "val_starts": 24,
                    "selected": int(winner["decisions"]),
                    "selected_passes": value(winner),
                    "endpoint_passes": value(candidates[-1]),
                    "start": int(candidates[0]["decisions"]),
                    "stop": int(candidates[-1]["decisions"]),
                }.items()
            )
            span = int(v["stop"]) - int(v["start"])
            left_sum = right_sum = 0
            for p, q in zip(candidates, candidates[1:]):
                gap = int(q["decisions"]) - int(p["decisions"])
                assert gap > 0
                left_sum += gap * value(p)
                right_sum += gap * value(q)
            area = (left_sum + right_sum) / (48 * span)
            name = "chord" if len(candidates) == 2 else "area"
            assert abs(area - float(v[name])) < 5.1e-10
            assert not v["area" if name == "chord" else "chord"]
        for role, (r,) in endpoints.items():
            actual = chosen.pop((run, role))
            assert {k: v for k, v in actual.items() if k != "role"} == r
    assert not chosen and not measured


def learning(inventory, curves, validation, out):
    fits = {r["run"]: r for r in inventory}
    levels = defaultdict(list)
    marks = defaultdict(list)
    for r in inventory:
        if int(r["searchable"]):
            key = (r["group"], r["method"], int(r["mark"]))
            marks[key].append((r, validation[r["actor"]]))
    for r in curves:
        f = fits[r["run"]]
        levels[f["group"], f["method"], r["series"]].append(r)
    series = []
    for (g, method, k), rows in sorted(marks.items()):
        x = np.array([q for _, q in rows])
        series.append(
            dict(
                group=g,
                method=method,
                mark=k,
                n=len(rows),
                min_steps=min(int(r["decisions"]) for r, _ in rows),
                max_steps=max(int(r["decisions"]) for r, _ in rows),
                standard=a.rounded(x[:, 0].mean() / 12),
                shifted=a.rounded(x[:, 1].mean() / 12),
                mean=a.rounded(x.mean() / 12),
                lowest=a.rounded(x.sum(1).min() / 24),
                highest=a.rounded(x.sum(1).max() / 24),
            )
        )
    summaries = []
    for (g, method, k), rows in sorted(levels.items()):
        n = int(rows[0]["chances"])
        assert all(n == int(r["chances"]) for r in rows)
        key = "area" if n > 2 else "chord"
        vals = np.array([float(r[key]) for r in rows])
        summaries.append(
            dict(
                group=g,
                method=method,
                series=k,
                chances=n,
                careers_or_fits=len(rows),
                kind=key,
                mean=a.rounded(vals.mean()),
                minimum=a.rounded(vals.min()),
                maximum=a.rounded(vals.max()),
                selected_mean_steps=a.rounded(np.mean([int(r["selected"]) for r in rows])),
                in_sample_gain_pp=a.rounded(
                    np.mean(
                        [100 * (int(r["selected_passes"]) - int(r["endpoint_passes"])) / 24 for r in rows]
                    )
                ),
            )
        )
    table(out / "validation_curves.csv", series)
    table(out / "area.csv", summaries)


def against_field(roles, observations, out):
    """Score fixed specialist episodes against each paired training block.

    These estimates vary the field and resets while holding Spring fixed.
    This is not the uncertainty of an algorithmic effect.
    """
    source = a.index(roles)
    results = []
    for age in ("matched", "early", "last", "best"):
        left = source["spring", "career", age]
        for g in ("academy", "memory", "double"):
            for m in sorted({k[1] for k in source if k[0] == g}):
                role = "best" if age == "best" else "last"
                if g == "double" and age in ("matched", "best"):
                    role = "matched" if age == "matched" else "best9"
                    if age == "best":
                        continue  # 9 versus 17 opportunities.
                units, x, y = a.pair(left, source[g, m, role], observations)
                for field, d in (
                    ("pass_pp", 100 * (x[..., 0] - y[..., 0])),
                    ("net_wins_pp", 100 * duel(x[..., 3], y[..., 3])),
                ):
                    for panel, z in a.parts(d):
                        tag = f"fixed-{age}-{g}-{m}-{role}-{field}-{panel}"
                        results.append(
                            dict(
                                fixed=age,
                                group=g,
                                method=m,
                                role=role,
                                field=field,
                                panel=panel,
                                field_seeds=len(units),
                                **effects(z, tag, len(units)),
                            )
                        )
    table(out / "fixed_spring_vs_field.csv", results)


def screening(academy, specialists):
    counts = Counter()
    used = []
    for rows, n, family in ((academy, 248, "academy"), (specialists, 6, "specialist")):
        assert len(rows) == n
        assert len({(r["group"], r["method"], r["seed"]) for r in rows}) == n
        for row in rows:
            assert row["family"] == family
            e, l = int(row["taught_24"]), int(row["last_24"])
            assert 0 <= e <= 24 and 0 <= l <= 24
            if e < 8:
                label = "not_acquired"
            elif e < l + 6:
                label = "no_decline"
            else:
                c0, c1 = int(row["taught_48"]), int(row["last_48"])
                label = (
                    "unconfirmed_competence"
                    if c0 < 16
                    else ("unconfirmed_decline" if c0 < c1 + 8 else "eligible")
                )
            assert label == row["category"]
            assert bool(row["taught_48"]) == (family == "specialist" or (e >= 8 and e - l >= 6))
            counts[family, label] += 1
            if family == "specialist":
                assert int(row["use"]) == 1
            elif int(row["use"]):
                assert label == "eligible"
                used.append(row["seed"])
    assert len(set(used)) == len(used) <= 6
    return counts
