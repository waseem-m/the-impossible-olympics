"""Recompute the released estimates using Python and NumPy. No weights or simulator needed."""
from pathlib import Path
from collections import Counter
import argparse
import gzip
import json

import numpy as np

from tier1.uncertainty import adaptation, take, estimate, holm, reassign

HOME = Path(__file__).resolve().parent/"evidence"
COHORTS = ("cat-sd1", "cat-living", "biped-living", "cat-running", "biped-running")
E = ("earth", "moon", "ice", "leg", "to_moon", "to_ice", "to_leg", "moon_ice", "ice_moon")
P = ("ordinary", "height", "spacing", "both")
C = ("T1", "T5", "T6")
K = ("parent", "random", "T8")


def unpack(folder, name):
    return json.loads(gzip.decompress((folder/(name+".json.gz")).read_bytes()))


def mm(x):
    return float(np.mean(x)) if len(x) else None


def avg(rows, k):
    return mm([r[k] for r in rows if r[k] is not None])


def summarize(rows, sprint):
    keys = (("metres", "credited", "time", "inverted", "survive") if sprint else
            ("legal", "prefix", "metres", "time", "hit", "fall", "timeout", "reached"))
    o = {k: avg(rows, k) for k in keys}
    o["n"] = len(rows)
    if sprint:
        o["commands_planned"] = np.mean([q["plan"] for q in rows], axis=0).tolist()
        o["commands_applied"] = np.mean([q["applied"] for q in rows], axis=0).tolist()
        # Only dynamic events have meaningful windows. Keep failed starts.
        changes = [r for r in rows if r["event"] in E[4:]]
        if changes:
            o["disruption_n"] = len(changes)
            for k in ("reached", "restored", "response", "recovery"):
                o[k] = avg(changes, k)
    else:
        o["finishes"] = int(sum(r["legal"] for r in rows))
        o["verdicts"] = dict(Counter(str(q["reason"]) for q in rows))
    return o


def report_group(sources, entries, name, results, sprint):
    """One row per fit (no duplication of a frozen reference), plus a pooled description."""
    labels = [(a, s) for a, s in sources if a == name]
    raw = []
    for (a, seed) in labels:
        rows = sources[(a, seed)]
        if entries:
            rows = [r for r in rows if r["event" if sprint else "panel"] in entries]
        if not rows:
            continue
        assert len(rows) == 96*len(entries)
        raw += rows
        results[str(seed)] = summarize(rows, sprint)
    if raw:
        results["all"] = summarize(raw, sprint)


def motor(d):
    sprint = d["study"] == "running"
    rows = {}
    for z in d["records"]:
        pair = (z["arm"], z["seed"])
        for r in z["rows"]:
            row = dict(r)
            if z.get("kind") == "attacked":
                row["event"] = "attacked_"+row["event"]
            rows.setdefault(pair, []).append(row)
    assert len(rows) == len({(u["seed"], u["arm"]) for u in d["records"]})
    result, effects, primary = {}, {}, {}
    groups = {u: [u] for u in (E if sprint else P)}
    field = "event" if sprint else "panel"
    if sprint:
        groups.update(dynamic=E[4:], fixed=E[:4], altered=E[1:4], nine=E,
                      attacked=["attacked_"+x for x in E[4:7]])
    else:
        groups.update(all_four=P, attacked=["attacked"])
    for name in sorted({a for a, s in rows}):
        result[name] = {}
        for g, entries in groups.items():
            res = {}
            report_group(rows, entries, name, res, sprint)
            if res:
                result[name][g] = res

    def extract(name, group, metric, seeds):
        out = []
        for s in seeds:
            data = rows[(name, 0 if (name, 0) in rows else s)]
            chosen = [r for r in data if r[field] in groups[group]]
            n = len(groups[group])
            assert len(chosen) == n*96
            assert all([r[field] for r in chosen[j:j+n]] == list(groups[group])
                       and len({r["key"] for r in chosen[j:j+n]}) == 1
                       for j in range(0, len(chosen), n))
            keys = [r["key"] for r in chosen[::n]]
            first = (6260000 if sprint else 6450000) if group == "attacked" else (6230000 if sprint else 6410000)
            assert keys == list(range(first, first+96))
            out.append(np.asarray([r[metric] for r in chosen], float).reshape(96, n).mean(1))
        return np.asarray(out)

    def add(label, x, test=None):
        effects[label] = estimate(x)
        if test:
            primary[test] = label

    allblocks = d["blocks"]
    if sprint:
        base = {"R1": None, "R3": None}
        def diff(left, right, g, v="metres"):
            use = allblocks if left in C and right in C else d["eligible"]
            return extract(left, g, v, use)-extract(right, g, v, use)
        for a, b in (("T6", "T5"), ("T6", "T1"), ("T5", "T1"), ("T8", "random"),
                     ("T8", "parent"), ("random", "parent")):
            if a in K and not d["eligible"]:
                continue
            ab = a+"-"+b
            for g in ("earth", "altered", "fixed", "dynamic", "nine"):
                tag = {"T6-T5": "R1", "T8-random": "R3"}.get(ab) if g == "dynamic" else None
                add(ab+"/"+g, diff(a, b, g), tag)
            for metric in ("survive", "inverted", "credited", "recovery"):
                add(ab+"/dynamic/"+metric, diff(a, b, "dynamic", metric))
            add(ab+"/specificity", diff(a, b, "dynamic")-diff(a, b, "fixed"))
            if ab == "T8-random":
                add(ab+"/attacked", diff(a, b, "attacked"))
        primary = {**base, **primary}
    else:
        def t(a, g, what="legal"):
            return extract(a, g, what, allblocks)
        for a in result:
            for g in P[1:]:
                v = t(a, g)-t(a, "ordinary")
                add(a+"/"+g+"-ordinary", v[:1] if (a, 0) in rows else v)
            cross = t(a, "both")-t(a, "height")-t(a, "spacing")+t(a, "ordinary")
            add(a+"/interaction", cross[:1] if (a, 0) in rows else cross)
        if d["study"] == "sd1":
            pairs = [("early", "late"), ("kl", "copy")]+[
                (a, b) for a in d["methods"] for b in ("ppo", "early", "late") if a != b]
        else:
            pairs = [("adversarial", "randomized"), ("adversarial", "ordinary"),
                     ("randomized", "ordinary")]+[(a, "parent") for a in d["methods"]]
        for a, b in pairs:
            tag = "H2-"+b if a == "adversarial" and b != "parent" else None
            for g in (*P, "all_four", "attacked"):
                if g in result[a] and g in result[b]:
                    x = t(a, g)-t(b, g)
                    if (a, 0) in rows and (b, 0) in rows:
                        x = x[:1]
                    add(a+"-"+b+"/"+g, x, tag if g == "ordinary" else None)
    return dict(levels=result, effects=effects, primary=primary)


def opposition(d):
    """Resampling units are paired practices and common keys. Keep entrants separate."""
    z = d["opponent"]
    if not z:
        return None
    timing = d["study"] == "running"
    if timing:
        bank = [z[str(s)] for s in d["eligible"]]
        x = np.array([r["scores"] for r in bank], float)[..., 0]
        c = np.array([r["state"] for r in bank], int)
        f = np.array([r["fixed"] for r in bank], int)
        alt = np.array([r["clock"] for r in bank], int)
        at_risk = np.array([r["active"] for r in bank])
        assert x.shape == (len(bank), 96, 3, 9)
        assert all(r["keys"] == list(range(6260000, 6260096)) for r in bank)
        entrants = d["eligible"]
    else:
        entrants = d["blocks"]
        assert z["keys"] == list(range(6450000, 6450096))
        h = len(entrants)
        x = np.broadcast_to(z["scores"], (h, 96, 6))[:, :, None, :]
        bank = [z["actions"][str(s)] for s in entrants]
        c = np.array([r["learned"] for r in bank], int)[:, :, None]
        f = np.array([r["fixed"] for r in bank], int)[:, None]
        alt = np.array([r["hand"] for r in bank], int)[:, :, None]
        at_risk = np.broadcast_to(z["active"], (h, 96))[:, :, None]
    assert at_risk.dtype == bool
    assert np.all((c >= 0) & (c < x.shape[-1]))
    assert np.all((f >= 0) & (f < x.shape[-1]))
    res = adaptation(x, c, f)
    res["blocks"] = entrants
    res["at_risk_counts"] = at_risk.sum(1).tolist()
    res["choices"] = np.eye(x.shape[-1], dtype=int)[c].sum(1).tolist()
    res["practice_optimum"] = f.tolist()
    res["clock" if timing else "hand"] = take(x, alt).mean((1, 2)).tolist()
    if not timing:
        res["ascending"] = x[..., 0].mean((1, 2)).tolist()
    else:
        res["clock_actions"] = np.eye(9, dtype=int)[alt].sum(1).tolist()
    # Conditioning only on the pre-change opportunity. Redo the assignment
    # distribution inside each such subset. Never used to pass a claim.
    res["opportunities"] = []
    for i in range(len(entrants)):
        keys = at_risk[i, :, -1]
        n = int(keys.sum())
        issued = (np.take_along_axis(at_risk[i], c[i], axis=-1) if timing
                  else at_risk[i])
        row = dict(eligible=n, issued=issued.mean(0).tolist())
        if n:
            y, plan = x[i:i+1, keys], c[i:i+1, keys]
            spot = float(take(y, plan).mean())
            fixed = float(take(y, np.broadcast_to(f[i:i+1, None, :], plan.shape)).mean())
            swap = float(reassign(y, plan, np.full((1, n), 1./n))[0, 0])
            row.update(learned=spot, fixed=fixed, reassigned=swap, vs_fixed=fixed-spot,
                       vs_reassigned=swap-spot)
        res["opportunities"].append(row)
    return res


def compute(folder, names=COHORTS):
    results, tests = {}, {}
    for name in names:
        data = unpack(folder, name)
        assert name == data["body"]+"-"+data["study"]
        m = motor(data)
        m["rival"] = opposition(data)
        m["seeds"] = data["blocks"]
        m["eligible"] = data.get("eligible", data["blocks"])
        results[name] = m
        for key, label in m["primary"].items():
            v = m["effects"].get(label, {})
            tests[name+"/"+key] = v["sign"] if v.get("blocks") == 3 else 1.
    if len(tests) == 8:
        results["holm"] = holm(tests)
    return results


def show(results):
    for name, payload in results.items():
        if name == "holm":
            print("Holm", payload)
            continue
        print(name, payload["seeds"], "eligible", payload["eligible"])
        for a, scores in payload["levels"].items():
            print(" ", a, *[f'{k} {scores[k]["all"][v]:.4f}' for k, v in
                       ([("dynamic", "metres"), ("earth", "metres")] if "dynamic" in scores else
                        [(g, "legal") for g in P]) if k in scores])
        for k, label in payload["primary"].items():
            if label is not None:
                eff = payload["effects"][label]
                print(k, round(eff["effect"], 4), np.round(eff["seeds"], 4))
        r = payload["rival"]
        if r:
            print("Dual gate", r["passes"], "fixed, reassignment",
                  *[np.round(r["benefit_"+k]["family"], 4) for k in ("fixed", "reassigned")])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=HOME/"scores")
    p.add_argument("--out", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--cohort", choices=COHORTS, action="append")
    a = p.parse_args()
    results = compute(a.source, a.cohort or COHORTS)
    show(results)
    if a.out:
        a.out.write_text(json.dumps(results, indent=2, sort_keys=True, allow_nan=False)+"\n")
    if a.check:
        from tier1.verify import verify
        verify(a.source, results)
