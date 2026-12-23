"""Prospective reset manifest and checkpoint opportunities. No policy calls."""
from itertools import permutations
from pathlib import Path
import argparse
import numpy as np
from .files import CHAIN, HERE, SLOT, digest, dump, read, sha

PANELS=("standard","shifted","novel")
BASE={"development":9_102_000,"validation":9_210_000,"final":9_300_000,
      "confirm":9_420_000,"pilot":9_510_000}
COUNT=dict(development=12,validation=12,final=96,confirm=24,pilot=24)
GRID=tuple(range(0,385,24))
DOUBLE=tuple(range(0,769,48))
EXTRA=(*sorted((*range(400,481,16),424)),488)
LOCK=HERE/"courses.json"
ORDERS=tuple(permutations((120,220,320)))


def trials(section):
    return [(name,BASE[section]+i) for name in
            (PANELS if section in ("development","final") else PANELS[:2])
            for i in range(COUNT[section])]


def geometry(name,k):
    if name=="novel":
        rng=np.random.Generator(np.random.PCG64([27200,k]))
        xs=[int(rng.integers(lo,hi+1)) for lo,hi in ((5300,6400),(12000,13800),(19100,20550))]
        heights=rng.integers(100,361,3).tolist()
    elif name=="standard":
        xs,heights=(6000,13000,20000),ORDERS[k%6]
    elif name=="shifted":
        xs,heights=(5500,13500,20000),[h+30 for h in ORDERS[k%6]]
    else:
        raise KeyError(name)
    return list(map(list,zip(xs,heights,strict=True)))


def bars(name,k):
    return tuple((x/1000,h/1000) for x,h in geometry(name,k))


def spring_step(slot):
    assert slot in (*GRID,*EXTRA)
    decided=slot*SLOT
    for (label,last),size in zip(CHAIN,(2048,2048,2048,2048,4096,4096),strict=True):
        if decided < last*size or label==CHAIN[-1][0]:
            assert decided%size==0 and 0<=decided<=last*size
            return label,decided//size
        decided-=last*size
    raise ValueError(slot)


def blueprint():
    plans={group:[[name,k,geometry(name,k)] for name,k in trials(group)] for group in BASE}
    assert len({k for g in BASE for _,k in trials(g)})==sum(COUNT.values())
    assert all(v%6==0 for v in [*BASE.values(),*COUNT.values()])
    assert len({tuple(bars("novel",k)) for n,k in trials("final") if n=="novel"})==96
    return dict(standard="P1/P2 v1",protocol=sha(HERE/"PROTOCOL.md"),
                generator=sha(Path(__file__)),units="millimetres",
                spring=[[i,*spring_step(i)] for i in (*GRID,*EXTRA)],panels=plans)


def verify():
    obj=blueprint()
    assert obj==read(LOCK)
    return digest(obj)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--freeze",action="store_true")
    if p.parse_args().freeze:
        dump(LOCK,blueprint())
    print(verify())
