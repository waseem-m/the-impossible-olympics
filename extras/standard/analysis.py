"""Evidence reducers. These operate on sealed, completed reports only."""

from collections import defaultdict

import numpy as np

from .statistics import LEVELS, duel, effects, flips, holm
from .files import table
from . import courses

PAIRS = (
    ("academy", "academy", "direct"),
    ("academy", "revisit", "academy"),
    *(("memory", "coach", v) for v in ("plain", "recent", "direct", "progressive")),
    *(
        ("single", "late-ppd", v)
        for v in ("late-ppo", "late-copy", "late-anchor", "cautious", "tether", "early")
    ),
    ("single", "late-copy", "late-ppo"),
    ("single", "early-ppd", "early"),
)
MEASURES = (
    "pass",
    "prefix",
    "metres",
    "finish",
    "contact",
    "fall",
    "timeout",
    "invalid",
    "contact_first",
    "fall_first",
    "strict",
    "native",
    "sensitive",
    "gap_ticks",
    "solver_mismatch",
    "hit8_mismatch",
    "boundary_mismatch",
    "swept",
    "commands",
    "stop",
)
IX = {k: i for i, k in enumerate(MEASURES)}


def parse(r):
    return [
        int(r["success"]),
        int(r["prefix"]),
        float(r["metres"]),
        int(r["finish"] or 0),
        int(r["hit"]) >= 0,
        int(r["fall"]) >= 0,
        r["status"] == "timeout",
        r["status"] == "invalid",
        r["status"] == "contact",
        r["status"] == "fall",
        int(r["strict"]),
        int(r["native"]),
        bool(r["mm"] and float(r["mm"]) <= 1.0),
        int(r["early_ticks"]),
        r["solver_hit"] != r["endpoint2"],
        r["endpoint2"] != r["endpoint8"],
        int(r["fall_mismatch"]),
        r["sweep"] == "overlap",
        int(r["commands"]),
        int(r["stop"]),
    ]


def cube(records, noise=False):
    y = {}
    d = 2 if noise else 1
    n = 24 if noise else 96
    for r in records:
        uid = r["actor"]
        if uid not in y:
            y[uid] = np.full((d, 3, n, len(IX)), np.nan)
        j = courses.PANELS.index(r["panel"])
        i = int(r["key"]) - courses.BASE["final"]
        h = int(r["draw"]) if noise else 0
        assert 0 <= i < n and 0 <= h < d and (noise or int(r["draw"]) == -1)
        assert np.isnan(y[uid][h, j, i, 0])
        y[uid][h, j, i] = parse(r)
    for v in y.values():
        assert np.isfinite(v).all()
        assert np.array_equal(v[..., IX["pass"]], v[..., IX["finish"]] > 0)
        assert (
            v[..., [IX[k] for k in ("pass", "fall_first", "contact_first", "invalid", "timeout")]].sum(-1)
            == 1
        ).all()
    return y


def rounded(x):
    return round(float(x), 6)


def primary_map(roles):
    result = defaultdict(list)
    for a in roles:
        if a["role"] == "last":
            m = a["method"]
            if a["group"] == "spring":
                result["single", "late"].append(a)
            elif a["group"] in ("rematch", "controls"):
                result["single", m].append(a)
            else:
                result[a["group"], m].append(a)
        elif a["group"] == "spring" and a["role"] in ("early", "matched", "best", "extended"):
            result["single", a["role"]].append(a)
    return result


def index(rows):
    ans = defaultdict(list)
    for a in rows:
        ans[a["group"], a["method"], a["role"]].append(a)
    return ans


def stack(rows, measurements):
    # Training clusters come first. Controls from the same fixed specialist
    # use one row per practice seed for conditional inference only.
    x = defaultdict(list)
    for a in rows:
        unit = a["root"] if a["group"] in ("archive", "repeat", "qualified") else str(a["seed"])
        x[unit].append((int(a["seed"]), measurements[a["actor"]]))
    assert len(set(len(v) for v in x.values())) == 1
    units = sorted(x)
    return units, np.array([[t for _, t in sorted(x[u], key=lambda p: p[0])] for u in units])


def pair(left, right, observed):
    a, x = stack(left, observed)
    b, y = stack(right, observed)
    if a != b:
        assert (len(a) == 1 and left[0]["group"] == "spring") or (
            len(b) == 1 and right[0]["group"] == "spring"
        )
        a = b if len(b) > len(a) else a
    # [unit,practice,action draw,course,key,measure]
    return a, *np.broadcast_arrays(x, y)


def parts(z):
    # No artificial extra replications from action samples or practice fits.
    assert z.ndim == 5
    for j, name in enumerate(LEVELS):
        x = z.mean(axis=(1, 2))
        yield name, (x.mean(axis=1) if j == 3 else x[:, j, :])


def estimates(x, tag, field, out):
    for c, y in parts(x):
        out.append(
            dict(
                contrast=tag,
                panel=c,
                metric=field,
                units=len(y),
                **effects(y, f"{tag}-{field}-{c}", len(y)),
            )
        )


def stats(a):
    n = len(a)
    passes = int(a[:, 0].sum())
    times = 0.002 * a[a[:, IX["finish"]] > 0, IX["finish"]]
    return dict(
        n=n,
        passes=passes,
        rate=rounded(passes / n),
        prefix=rounded(a[:, 1].mean()),
        metres=rounded(a[:, 2].mean()),
        legal_s=rounded(times.mean()) if len(times) else "",
        **{
            t: int(a[:, IX[t]].sum())
            for t in ("fall", "contact", "contact_first", "fall_first", "timeout", "invalid", "strict")
        },
    )


def boards(rows, obs, out):
    board = []
    people = []
    degradation = []
    clusters = []
    for key, group in sorted(index(rows).items()):
        g, m, role = key
        tag = dict(group=g, method=m, role=role)
        units, z = stack(group, obs)
        basis = (
            "practice"
            if g in ("rematch", "controls", "opening") and len(units) > 1
            else "resets" if len(units) == 1 else "origin"
        )
        for a in group:
            w = obs[a["actor"]]
            for j, c in enumerate(LEVELS):
                arr = w[:, j] if j != 3 else w
                people.append(
                    dict(
                        **tag,
                        seed=a["seed"],
                        root=a["root"],
                        mark=a["mark"],
                        decisions=a["decisions"],
                        actor=a["actor"],
                        panel=c,
                        **stats(arr.reshape(-1, len(IX))),
                    )
                )
        for j, (c, y) in enumerate(parts(z[..., 0])):
            arr = z[:, :, :, j] if j != 3 else z
            r = stats(arr.reshape(-1, len(IX)))
            effects_by_seed = effects(y, "board-" + str(key) + "-" + c, len(y))
            assert abs(r["rate"] - effects_by_seed["effect"]) <= 1.01e-6
            board.append(
                dict(
                    **tag,
                    panel=c,
                    basis=basis,
                    units=len(y),
                    **r,
                    low=effects_by_seed["low"],
                    high=effects_by_seed["high"],
                    minimum=effects_by_seed["unit_min"],
                    maximum=effects_by_seed["unit_max"],
                )
            )
            clusters.extend(
                dict(**tag, panel=c, unit=u, success=rounded(v.mean()))
                for u, v in zip(units, y, strict=True)
            )
        for j, c in enumerate(LEVELS[1:3], 1):
            delta = (z[:, :, :, j, :, 0] - z[:, :, :, 0, :, 0]).mean(axis=(1, 2)) * 100
            degradation.append(
                dict(
                    **tag,
                    panel=c,
                    units=len(units),
                    basis=basis,
                    **effects(delta, "shift-" + str(key) + c, len(units)),
                )
            )
    table(out / "athletes.csv", people)
    table(out / "board.csv", board)
    table(out / "units.csv", clusters)
    table(out / "shift_minus_standard_pp.csv", degradation)


def comparisons(rows, obs, out):
    lookup = primary_map(rows)
    contrasts = []
    seeds = []
    pvalues = {}
    extra = [("single", "late-ppd", n) for n in ("critic", "historical", "late")]
    extra += [("single", "late-anchor", n) for n in ("late-ppo", "late-copy", "early")]
    extra += [
        ("single", m, n)
        for m in ("late-ppo", "late-copy", "cautious", "tether", "critic", "historical")
        for n in ("early", "late")
    ]
    extra += [("single", "late-anchor", "late")]
    extra += [("single", "early-ppd", n) for n in ("early-ppo", "early-anchor")]
    extra += [("single", "early", n) for n in ("matched", "late", "best", "extended")]
    extra += [("memory", "coach", n) for n in ("late", "review")]
    extra += [
        ("double", n, "direct") for n in ("coach", "plain", "extended-coach", "extended", "progressive")
    ]
    extra += [
        ("paired", "academy-query-original", "academy-demo-original"),
        ("paired", "academy-query-preview", "academy-query-original"),
    ]
    extra += [
        (g, m, v)
        for g in ("repeat", "archive", "qualified")
        for m, v in (
            ("ppd", "ppo"),
            ("copy", "ppo"),
            ("anchor", "ppo"),
            ("ppd", "copy"),
            ("ppd", "anchor"),
            ("ppd", "early"),
            ("ppd", "late"),
            ("anchor", "early"),
            ("copy", "early"),
            ("ppo", "early"),
            ("early", "late"),
        )
        if (g, m) in lookup
    ]
    kinds = {}
    for cohort, left, right in (*PAIRS, *extra):
        tag = f"{cohort}/{left}-{right}"
        names, a, b = pair(lookup[cohort, left], lookup[cohort, right], obs)
        delta = 100 * (a[..., 0] - b[..., 0])
        pay = duel(a[..., 3], b[..., 3])
        if (cohort, left, right) in PAIRS:
            assert len(names) in (8, 16)
            pvalues[tag] = flips(delta.mean(axis=(1, 2, 3, 4)))
        kinds[tag] = (cohort, left, right)
        estimates(delta, tag, "pass_pp", contrasts)
        estimates(100 * pay, tag, "net_wins_pp", contrasts)
        for i, u in enumerate(names):
            x, y = delta[i], pay[i]
            seeds.append(
                dict(
                    contrast=tag,
                    unit=u,
                    difference_pp=rounded(x.mean()),
                    wins=int((y > 0).sum()),
                    ties=int((y == 0).sum()),
                    losses=int((y < 0).sum()),
                )
            )
    assert len(pvalues) == 14
    corrected = holm(pvalues)
    for r in contrasts:
        label = r["contrast"]
        r["cohort"], r["left"], r["right"] = kinds[label]
        include = r["panel"] == "mean" and r["metric"] == "pass_pp" and label in pvalues
        r["raw_p"] = pvalues[label] if include else ""
        r["holm"] = corrected[label] if include else ""
    table(out / "comparisons.csv", contrasts)
    table(out / "head_to_head_by_unit.csv", seeds)


def recovery(rows, obs, out):
    lookup = primary_map(rows)
    total = []
    paired = []
    for group in ("single", "repeat", "archive", "qualified"):
        if (group, "early") not in lookup:
            continue
        methods = (
            (
                "late-ppo",
                "late-copy",
                "late-anchor",
                "late-ppd",
                "cautious",
                "critic",
                "tether",
                "historical",
                "early-ppo",
                "early-ppd",
                "early-anchor",
                "early-copy",
            )
            if group == "single"
            else ("ppo", "copy", "anchor", "ppd")
        )
        for method in methods:
            t = lookup[group, method]
            units, a, b = pair(t, lookup[group, "early"], obs)
            _, _, c = pair(t, lookup[group, "late"], obs)
            u = a[..., 0].astype(bool)
            early = b[..., 0].astype(bool)
            late = c[..., 0].astype(bool)
            for j, panel in enumerate(LEVELS):

                def summarise(z):
                    return z[:, :, :, j, :] if j < 3 else z

                masks = [
                    ("lost", early & ~late),
                    ("newer", late & ~early),
                    ("both", late & early),
                    ("neither", ~late & ~early),
                ]
                assert sum(x.sum() for _, x in masks) == u.size
                for kind, x in masks:
                    denominator = int(summarise(x).sum())
                    yes = int(summarise(u & x).sum())
                    total.append(
                        dict(
                            group=group,
                            method=method,
                            panel=panel,
                            bucket=kind,
                            eligible=denominator,
                            passed=yes,
                            failed=denominator - yes,
                            rate=rounded(yes / denominator) if denominator else "",
                        )
                    )
                    for i, unit in enumerate(units):
                        paired.append(
                            dict(
                                group=group,
                                method=method,
                                panel=panel,
                                bucket=kind,
                                unit=unit,
                                eligible=int(summarise(x)[i].sum()),
                                passed=int(summarise(u & x)[i].sum()),
                            )
                        )
    table(out / "recovery.csv", total)
    table(out / "recovery_by_unit.csv", paired)


def opportunities(rows, obs, out):
    groups = index(rows)
    estimates_table = []
    for (g, m, k), values in sorted(groups.items()):
        if k not in ("best", "best2x", "best9", "extended", "shared3"):
            continue
        endpoint = "matched" if k == "best9" or (k == "best" and g == "spring") else "last"
        other = groups[g, m, endpoint]
        u, x, y = pair(values, other, obs)
        for pn, delta in parts(100 * (x[..., 0] - y[..., 0])):
            estimates_table.append(
                dict(
                    group=g,
                    method=m,
                    series=k,
                    versus=endpoint,
                    units=len(u),
                    panel=pn,
                    selected_earlier=sum(
                        int(a["decisions"]) < int(b["decisions"])
                        for a, b in zip(
                            sorted(values, key=lambda r: r["run"]),
                            sorted(other, key=lambda r: r["run"]),
                            strict=True,
                        )
                    ),
                    **effects(delta, f"select-{g}-{m}-{k}-{pn}", len(u)),
                )
            )
    table(out / "selection_effect.csv", estimates_table)


def noise_check(rows, obs, noisy, out):
    results = []
    for (g, m, role), values in sorted(index(rows).items()):
        if (g == "spring" and role in ("early", "last")) or (
            g in ("rematch", "controls") and role == "last"
        ):
            units, x = stack(values, obs)
            _, y = stack(values, noisy)
            x = x[:, :, :, :, :24, 0]
            y = y[..., 0]
            for (p, d), (_, s) in zip(parts(x), parts(y), strict=True):
                results.append(
                    dict(
                        group=g,
                        method=m,
                        role=role,
                        panel=p,
                        n=len(units),
                        deterministic=rounded(d.mean()),
                        stochastic=rounded(s.mean()),
                        **effects((s - d) * 100, f"noise-{g}-{m}-{p}-{role}", len(units)),
                    )
                )
    table(out / "deployment.csv", results)


def diagnostics(obs, out):
    results = []
    for uid, a in obs.items():
        for j, c in enumerate(courses.PANELS):
            z = a[0, j]
            ok = z[:, 0] > 0
            results.append(
                dict(
                    actor=uid,
                    panel=c,
                    n=len(z),
                    passed=int(ok.sum()),
                    **{
                        k: int(z[:, IX[k]].sum())
                        for k in (
                            "native",
                            "sensitive",
                            "strict",
                            "swept",
                            "boundary_mismatch",
                            "hit8_mismatch",
                            "solver_mismatch",
                            "commands",
                            "stop",
                        )
                    },
                    truncated_early=int((z[:, IX["gap_ticks"]] > 0).sum()),
                    largest_gap=int(z[:, IX["gap_ticks"]].max()),
                )
            )
    table(out / "judging.csv", results)


def main(rows, obs, noisy, out, screens=()):
    assert {a["actor"] for a in rows} == set(obs)
    keep = {f"specialist-{r['seed']}" for r in screens if r["category"] == "eligible"}
    subset = [dict(a, group="qualified") for a in rows if a["group"] == "repeat" and a["root"] in keep]
    assert {a["root"] for a in subset} == keep
    rows = [*rows, *subset]
    boards(rows, obs, out)
    comparisons(rows, obs, out)
    recovery(rows, obs, out)
    opportunities(rows, obs, out)
    noise_check(rows, obs, noisy, out)
    diagnostics(obs, out)
