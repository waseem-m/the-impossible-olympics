"""Preassigned full-career schedules, checkpoint exams and run groups."""
import argparse
from pathlib import Path

from academy.environment import EXAMS
from academy.timetable import PREP, GRAD, ends
from memory.grade import grade
from memory.train import SLOTS, run, curriculum

SEEDS = tuple(range(4101, 4117))
PROBE = range(411000, 411024)
EXAM = range(411000, 411096)
TOUR = range(412002, 412050)
RESTART = range(413004, 413052)
ARMS = ("plain", "coach", "recent", "review", "late")
CURVE = (3, 4, 12, 20, 28, 36, 52, 64, 80, 96, 112, 128)


def boundary(arm):
    initial = list(GRAD if arm == "review" else PREP)
    if arm == "late":
        initial[0] = ("stand", 3)
    return ends(initial)


def menu(arm, seed):
    """Scheduled lesson and race assessments. Only one entry per key."""
    tests = {(u * 3, skill): PROBE for u in CURVE for skill in ("stand", "recover", "run", "race")}
    tests.update({(u * 3, t): PROBE for t, u in boundary(arm).items()})
    if arm == "late":
        for u in (123, 124):
            for t in ("stand", "race"):
                tests[u * 3, t] = PROBE
    for t in EXAMS:
        tests[SLOTS, t] = PROBE
    tests[SLOTS, "race"] = EXAM
    tests[SLOTS, "tour"] = TOUR
    available = curriculum(arm, seed)[1] | {60}
    assert all(k in available for k, _ in tests)
    return tests


def arms(weight):
    assert weight in (.3, 3., 30.)
    return {a: weight if a in ("coach", "recent") else 0. for a in ARMS}


def main(a):
    weights = arms(a.weight)
    assert set(a.seeds) <= set(SEEDS) and len(set(a.seeds)) == len(a.seeds)
    if a.operation == "train":
        run(a.root, weights, a.seeds, SLOTS, a.workers)
    else:
        grade(a.root, weights, a.seeds, SLOTS, menu, a.output or (a.root / "grades"), a.workers)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("operation", choices=("train", "grade"))
    p.add_argument("root", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--weight", type=float, required=True)
    p.add_argument("--workers", type=int, default=10)
    main(p.parse_args())
