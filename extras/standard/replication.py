"""One earlier teacher per career, never one independent career per practice seed."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

from . import catalog, controls, pipeline, restore
from .files import PRIOR, OUT, WORK, data, dump, read, sha, table

SEEDS = controls.SEEDS[:4]
ARMS = ("ppo", "copy", "anchor", "ppd")
SCREEN = OUT / "screen"
PRIORITY = dict(direct=0, ramp=1, progressive=1, plain=2, academy=2, coach=3)


def choose(rows):
    """Prespecified priority, independent of how large each decline was."""
    eligible = [r for r in rows if r["category"] == "eligible" and r["family"] == "academy"]
    chosen = set()
    for r in sorted(
        eligible,
        key=lambda x: (int(x["seed"]), x["group"] == "double", PRIORITY.get(x["method"], 4), x["method"]),
    ):
        if int(r["seed"]) not in chosen and len(chosen) < 6:
            r["use"] = 1
            chosen.add(int(r["seed"]))
    return chosen


def archive(ns):
    pipeline.locked("main", ns)
    groups = defaultdict(list)
    for a in data(OUT / "locks" / ns / "main/validation.csv"):
        if a["group"] in ("academy", "memory", "double"):
            groups[a["run"]].append(a)
    assert len(groups) == 248
    cases = []
    for run, marks in groups.items():
        assert len(marks) == 17
        rows = sorted(marks, key=lambda x: int(x["decisions"]))
        teacher = max(rows[:-1], key=lambda x: int(x["passes"]))
        cases.append(("academy", teacher, rows[-1]))
    return cases


def fixed(ns, workers):
    records = {}
    for s, k in product(restore.CAREERS, (1280, 1792)):
        f = restore.ready(s) / f"{k}.pt"
        records[s, k] = catalog.row(
            "specialists",
            "career",
            s,
            k,
            "spring:cadence/long",
            catalog.weight(f),
            f,
            PRIOR,
            k * 4096,
            "round",
            f"new-{s}",
            target=0,
            search=False,
        )
    rows = list(records.values())
    table(SCREEN / "fixed.csv", rows)
    scores = assess("fixed", "validation", rows, ns, workers)
    for r in rows:
        r["passes"] = scores[r["actor"]]
    return [("specialist", records[s, 1280], records[s, 1792]) for s in restore.CAREERS]


def assess(name, phase, rows, ns, workers):
    if not rows:
        return {}
    actors = pipeline.unique(rows)
    pipeline.batch(name, phase, actors, workers, ns)
    scores = Counter()
    for r in pipeline.collect(ns, phase, actors):
        scores[r["actor"]] += int(r["success"])
    return scores


def screen(which, workers):
    ns = pipeline.namespace()
    cases = archive(ns) if which == "academy" else fixed(ns, workers)

    def eligible(a, b):
        return int(a["passes"]) >= 8 and int(a["passes"]) - int(b["passes"]) >= 6

    pairs = [z for t, a, b in cases if t == "specialist" or eligible(a, b) for z in (a, b)]
    confirmed = assess(which, "confirm", pairs, ns, workers)
    review = []
    for family, a, b in cases:
        check = family == "specialist" or eligible(a, b)
        e, l = int(a["passes"]), int(b["passes"])
        e2, l2 = (confirmed[a["actor"]], confirmed[b["actor"]]) if check else ("", "")
        status = (
            "not_acquired"
            if e < 8
            else (
                "no_decline"
                if e - l < 6
                else (
                    "unconfirmed_competence"
                    if e2 < 16
                    else "unconfirmed_decline" if e2 - l2 < 8 else "eligible"
                )
            )
        )
        review.append(
            dict(
                family=family,
                group=a["group"],
                method=a["method"],
                seed=a["seed"],
                teacher=a["origin"],
                teacher_sha=a["source_sha"],
                start=b["origin"],
                start_sha=b["source_sha"],
                teacher_decisions=a["decisions"],
                decisions=b["decisions"],
                target=b["target"],
                taught_24=e,
                last_24=l,
                taught_48=e2,
                last_48=l2,
                category=status,
                use=int(family == "specialist"),
            )
        )
    choose(review)
    f = SCREEN / (which + ".csv")
    table(f, review)
    dump(
        f.with_suffix(".json"),
        dict(
            selection=sha(f),
            protocol=restore.SCHEDULE,
            engine=ns,
            code=sha(Path(__file__)),
            category=Counter(r["category"] for r in review),
        ),
    )
    print(which, len(review), "screened", sum(r["use"] for r in review), "continued")


def selected(family):
    f = SCREEN / (family + ".csv")
    stamp = read(f.with_suffix(".json"))
    assert stamp["selection"] == sha(f) and stamp["protocol"] == restore.SCHEDULE
    assert stamp["code"] == sha(Path(__file__)) and stamp["engine"] == pipeline.namespace()
    for item in data(f):
        if int(item["use"]):
            assert sha(WORK / item["teacher"]) == item["teacher_sha"]
            assert sha(WORK / item["start"]) == item["start_sha"]
            yield item


def group(a):
    return a["family"] + "-" + str(a["seed"])


def jobs(family):
    return [
        (group(c), mode, seed, WORK / c["start"], WORK / c["teacher"])
        for c in selected(family)
        for seed, mode in product(SEEDS, ARMS)
    ]


def check(case, seed):
    docs = [controls.receipt(group(case), a, seed) for a in ARMS]
    for k in ("before", "stream", "rng", "start", "teacher", "settings"):
        assert all(a[k] == docs[0][k] for a in docs)
    assert docs[0]["teacher"] == case["teacher_sha"] and docs[0]["start"] == case["start_sha"]


def entries():
    for which in ("specialist", "academy"):
        for case in selected(which):
            special = which == "specialist"
            view = "spring:cadence/long" if special else "academy"
            base = "repeat" if special else "archive"
            source = int(case["seed"])
            root = group(case)
            for age, field in (("early", "teacher"), ("late", "start")):
                file = WORK / case[field]
                steps = int(case["teacher_decisions" if age == "early" else "decisions"])
                yield catalog.row(
                    base,
                    age,
                    source,
                    0,
                    view,
                    catalog.weight(file),
                    file,
                    steps,
                    0,
                    "frozen",
                    root,
                    search=False,
                )
            for j, seed in enumerate(SEEDS):
                check(case, seed)
                for m in ARMS:
                    for r in controls.entry(
                        root,
                        m,
                        seed,
                        WORK / case["start"],
                        int(case["decisions"]),
                        base,
                        root,
                        view,
                        int(case["target"]),
                    ):
                        r["run"] = catalog.label(base, m, 10 * source + j)
                        r["seed"] = 10 * source + j
                        yield r


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("family", choices=("academy", "specialist"))
    p.add_argument("action", choices=("screen", "train"))
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    if a.action == "screen":
        screen(a.family, a.workers)
    else:
        work = jobs(a.family)
        if work:
            controls.execute(work, a.workers, lambda x: None)
            for c in selected(a.family):
                for seed in SEEDS:
                    check(c, seed)
        else:
            print("No eligible records")
