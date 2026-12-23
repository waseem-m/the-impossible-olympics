"""Construct the finite study graph. Batches are restartable, never self-expanding."""
from argparse import ArgumentParser
from pathlib import Path

from tier1.batch import core, job, run
from tier1.common import SEEDS, CORE, FORK, HOME, read, save, root


def coaches():
    for b in SEEDS:
        yield job("catalogue-"+b, "rivals", b, "catalogue")
    for b in SEEDS:
        for s in opponents(b):
            yield job(f"course-{s}", "rivals", b, "layout", s, needs=["catalogue-"+b])


def opponents(b):
    base = 74101 if b == "cat" else 74111
    return range(base, base+3)


def hurdles():
    for b, study, group, arms, refs in (
        ("cat", "sd1", range(75201, 75205), ("ppo", "kl", "copy"), ("early", "late")),
        ("biped", "living", opponents("biped"), ("ordinary", "randomized", "adversarial"), ("parent",)),
        ("cat", "living", opponents("cat"), ("ordinary", "randomized", "adversarial"), ("parent",))
    ):
        fits = []
        for s in group:
            for arm in arms:
                name = f"fit-{s}-{arm}"
                yield job(name, "refinement", b, arm, s)
                fits.append(name)
        lock = f"seal-{study}-{b}"
        yield job(lock, "examine", b, "seal-"+study, needs=fits)
        if study == "living":
            yield job("challenge-"+b, "examine", b, "layout", needs=[lock])
        for a in refs:
            yield job(f"frozen-{b}-{a}", "examine", b, a, needs=[lock])
        for s in group:
            for arm in arms:
                yield job(f"score-{s}-{arm}", "examine", b, arm, s, needs=[lock])


def sprint(b):
    for s in SEEDS[b]:
        yield job(f"rank-{s}", "sprint", b, s, "rank")
        yield job(f"practice-{s}", "sprint", b, s, "table", needs=[f"rank-{s}"])
    for s in SEEDS[b]:
        for mode in ("state", "clock"):
            yield job(f"{mode}-{s}", "rivals", b, mode, s, needs=[f"practice-{s}"])
        for a in FORK:
            yield job(f"child-{s}-{a}", "rivals", b, a, s, needs=[f"state-{s}"])
        yield job(f"test-{s}", "examine", b, "timing", s,
                  needs=[f"clock-{s}", *[f"child-{s}-{a}" for a in FORK]])
    # Every motor policy and every rival rule is frozen before opening this body's ordinary panel.
    frozen = [f"child-{s}-{a}" for s in SEEDS[b] for a in FORK]
    frozen += [f"clock-{s}" for s in SEEDS[b]]
    for a in (*CORE, *FORK, "parent"):
        for s in SEEDS[b]:
            yield job(f"ordinary-{s}-{a}", "sprint", b, s, a, needs=frozen)


def plan(stage):
    if stage == "core":
        return core()
    if stage == "calibration":
        return [job(k, "calibrate", k) for k in ("cat", "biped", "screen")]
    if stage == "rewind":
        return [job("earlyfork", "rewind")]
    if stage == "coaches":
        return list(coaches())
    if stage == "hurdles":
        return list(hurdles())
    if stage == "running":
        return [t for b in ("biped", "cat") for t in sprint(b)]
    if stage in SEEDS:
        return list(sprint(stage))
    raise ValueError(stage)


def preflight(stage):
    if stage in ("cat", "biped", "running"):
        bodies = SEEDS if stage == "running" else (stage,)
        for b in bodies:
            for s in SEEDS[b]:
                for a in CORE:
                    if b == "cat" and a == "T1":
                        continue
                    assert read(root()/"motor"/b/f"{s}-{a}"/"done.json")["samples"] > 0
    if stage in ("coaches", "hurdles"):
        for b in SEEDS:
            if read(root()/"living"/b/"calibration/decision.json")["selected"] and stage == "hurdles":
                for s in opponents(b):
                    assert read(root()/"living"/b/f"rival-{s}"/"done.json")["steps"] == 32768
    if stage == "hurdles":
        assert len(read(root()/"sd1/screen/decision.json")["screened"]) == 10


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    names = ("core", "calibration", "coaches", "rewind", "hurdles", "cat", "biped", "running")
    p.add_argument("stage", choices=(*names, "full"))
    p.add_argument("--state", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    stages = ("core", "calibration", "coaches", "rewind", "hurdles", "running") if a.stage == "full" else (a.stage,)
    for stage in stages:
        preflight(stage)
        run(plan(stage), a.state.resolve()/stage, a.workers)
