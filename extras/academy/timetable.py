"""Fixed practice timetables. No pass-dependent extra decisions."""
from collections import Counter
import numpy as np

ARMS = ("direct", "ramp", "academy", "mix", "revisit", "no-up", "run-first")
PREP = (("stand",4), ("recover",8), ("run",16), ("up",8), ("stride",16), ("low",12))
GRAD = tuple((task,count*3//4) for task,count in PREP)


def blocks(pairs):
    return [task for task,count in pairs for _ in range(count)]


def ends(pairs):
    return dict(zip([task for task,_ in pairs],map(int,np.cumsum([n for _,n in pairs]))))


def plan(name, seed):
    # In units of 1/128 of the decision budget. A unit is one or more slots.
    rng = np.random.default_rng([85831, seed])
    if name=="direct":
        return ["race"]*128
    if name=="ramp":
        return ["low"]*32+["medium"]*32+["race"]*64
    stages = list(PREP)
    if name=="run-first":
        stages.insert(0, stages.pop(2))
    if name=="no-up":
        stages[3] = ("stride",8)
    if name=="revisit":
        # Three quarters of each lesson in sequence. Then eight fresh quizzes.
        refresh = blocks((t,n//4) for t,n in PREP)
        rng.shuffle(refresh)
        order = blocks(GRAD)
        for i in range(0,len(refresh),2):
            order += ["race"]*4+refresh[i:i+2]+["race"]*4
        return order
    if name=="mix":
        # Reserve the same four uninterrupted race units at the end as Revisit.
        order = blocks(PREP)+["race"]*60
        rng.shuffle(order)
        return order+["race"]*4
    if name not in ("academy","run-first","no-up"):
        raise ValueError(name)
    return blocks(stages)+["race"]*64


def schedule(name, slots, seed):
    if slots%128 or slots<=0:
        raise ValueError("Use a positive multiple of 128 slots")
    order = plan(name,seed)
    assert len(order)==128 and order[-4:]==["race"]*4
    if name in ("revisit","mix","run-first"):
        assert Counter(order)==Counter(plan("academy",seed))
    return [task for task in order for _ in range(slots//128)]


def snapshots(name):
    # Regular learning curves plus exact diagnostic boundaries.
    marks = set(range(0,129,8))
    for stages in (PREP,GRAD,(PREP[2],*PREP[:2],*PREP[3:])):
        marks.update(ends(stages).values())
    if name=="revisit":
        marks.update(52+10*j+d for j in range(8) for d in (0,2))
    return sorted(marks)
