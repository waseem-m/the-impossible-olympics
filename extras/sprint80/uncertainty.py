"""Secondary paired resampling over training seeds and common reset keys."""
import csv
from pathlib import Path
import numpy as np


def main():
    with (Path(__file__).parent/"data/times.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==700
    keys = sorted({r["key"] for r in rows})
    families = sorted({r["family"] for r in rows})
    assert len(keys)==100 and len(families)==7
    rows.sort(key=lambda r:(r["key"],r["family"]))

    def times(name):
        return np.array([int(r[name] or 9999) for r in rows]).reshape(100,7)

    def win(t,u):
        return ((t<9999)&(t<=u)).astype(float)

    def athletes(name):
        return np.array([times(f"{name}-{s}") for s in range(701,709)])

    def panel(t):
        return np.mean([win(t,times(n)) for n in ("seven","varied","pace","gauge")],axis=(0,3))

    rng = np.random.default_rng(909)
    seeds = rng.integers(8,size=(10000,8,1))
    courses = rng.integers(100,size=(10000,1,100))

    def interval(label,x):
        res = x[seeds,courses].mean(axis=(1,2))
        print(label,round(100*x.mean(),3),np.round(100*np.quantile(res,[.025,.975]),3))

    a,b = athletes("fast-true"),athletes("fast-range")
    interval("panel",panel(athletes("win-true"))-panel(a))
    m = win(a,b)-win(b,a)
    wide = families.index("wide")
    interval("wide",m[:,:,wide])
    interval("wide minus narrow",m[:,:,wide]-m[:,:,families.index("26n")])
    interval("wide qualification",((a<9999).astype(float)-(b<9999))[:,:,wide])


if __name__=="__main__":
    main()
