"""Archive-backed continuations and exact boundary checks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import subprocess
from time import monotonic

from archive_store import artifacts
from refinement.earth import fit
from tier1.common import save, stamp
from tier1_improvement.earth_extensions import INITIAL, LEAP

GRIDS={"A":(300,500,750,1000,1500,2000,2500,3000),
       "Leap":(150,225,300,400,500,700,1000)}


def run(kind,workers,cutoff):
    out=artifacts("overnight-"+kind.lower(),expected=1<<29)
    out.mkdir()
    if kind=="A":
        names=[f"A-cell{i}-{seed}" for i in (2,3) for seed in (190451,190452)]
        origins=INITIAL/"motor"; age=225; lr=None
    else:
        names=[f"seed-{seed}" for seed in (190461,190462)]
        origins=LEAP; age=75; lr=.000020
        # Lower-rate intervention must start from age zero, not a 450k state.
        from overnight.ppo import run_leap
        out.rmdir()
        return run_leap(workers,cutoff)
    save(out/"registration.json",dict(kind=kind,jobs=names,ages=GRIDS[kind],started=stamp(),
         code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),cutoff=cutoff,
         rate="Original absolute Tier 1 9M schedule; unchanged through 3M"))
    start=monotonic()
    with ProcessPoolExecutor(workers) as pool:
        results=list(pool.map(fit,[(kind,n,out,cutoff,origins/n,age,GRIDS[kind],lr) for n in names]))
    save(out/"complete.json",dict(results=results,seconds=monotonic()-start,finished=stamp()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("kind",choices=GRIDS)
    p.add_argument("--workers",type=int,required=True)
    p.add_argument("--cutoff",type=float,required=True)
    a=p.parse_args()
    run(a.kind,a.workers,a.cutoff)
