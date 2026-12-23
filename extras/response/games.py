"""Freeze independent school and examination matchups, sharing the pilot's physical checks."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from response import pilot as p, engine as e

SPLITS = ("school","exam")
RANGES = (range(379000,379400),range(380000,380480))
SEEDS = (tuple(range(7102,7107)),tuple(range(7107,7113)))
RNG = (57020,57021)
PUBLIC = e.HERE/"evidence"
RULE = e.HERE/"DEFENCE.md"


def design(split):
    i = SPLITS.index(split)
    plan = p.plans(RANGES[i],SEEDS[i])
    assert Counter(j[:2] for j in plan)=={(m,s):40 for m in e.OPPONENTS for s in SEEDS[i]}
    assert len(set(plan))==len(RANGES[i])
    return plan,RNG[i]


def inspect(split,dest=None):
    if dest is None:
        dest = PUBLIC/split
    plan,seed = design(split)
    x,data = p.inspect(dest,plan,seed,RULE)
    seen = data["lag"][:,:,0]>=0
    assert np.array_equal(np.any(x!=0.,axis=-1),seen)
    assert np.array_equal(np.sort(data["slot"][0,:,0]),np.sort(data["slot"][1,:,0]))
    if not seen.all():
        assert not np.any(np.ptp(data["metres"][~seen],axis=-1))
    return x,data


if __name__=="__main__":
    a = ArgumentParser()
    a.add_argument("split",choices=SPLITS)
    a.add_argument("--dest",type=Path)
    a.add_argument("--workers",type=int,default=3)
    o = a.parse_args()
    if o.dest:
        plan,rng = design(o.split)
        p.collect(o.dest,plan,rng,RULE,o.workers)
    inspect(o.split,o.dest)
