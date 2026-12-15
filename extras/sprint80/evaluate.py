"""Development evaluation grids for the fixed-distance study."""
from sprint80.bench import write
from sprint80.race import ROOT,FAMILIES
from sprint80.learn import POOL
from argparse import ArgumentParser


def jobs(batch,start,n,step,offset=0):
    entries=[(m,"true") for m in (*POOL,"usual","repeat","vault")]+[("vault",40)]
    if batch:
        for path in sorted((ROOT/batch).glob("*/settings.json")):
            name=(path.parent/str(step)).with_suffix(".pt")
            assert name.exists(),name
            entries.append((str(name.relative_to(ROOT)),40 if "-range-" in str(path) else "true"))
    return [(m,key,f,r,False) for key in range(start+offset,start+n)
            for f in FAMILIES for m,r in entries]


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("batch")
    p.add_argument("start",type=int)
    p.add_argument("n",type=int)
    p.add_argument("step",type=int)
    p.add_argument("--workers",type=int,default=14)
    a=p.parse_args()
    write(ROOT/f"{a.batch}-{a.step}.csv",jobs(a.batch,a.start,a.n,a.step),a.workers,check=a.batch=='confirm')
