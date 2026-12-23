"""Run a registered rate reheat from the archived six matched hurdle states."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import subprocess
from time import monotonic

from archive_store import artifacts
from refinement.hurdles import ARCHIVE, DESIGN, run_piece
from tier1.common import read, save, stamp

AGES=(1536,1664,1792,1920,2048,2304,2560,2816,3072)


def rate(age):
    return .000009 + .000009 * max(0.,(2048-age)/511)


def fit(j):
    name,out,cutoff=j
    source=ARCHIVE/"fits"/name
    path=out/name
    path.mkdir()
    save(path/"config.json",read(source/"config.json"))
    proof=run_piece(source,1152,1280,path,float("inf"),validation=True)
    save(path/"resume-validation.json",proof)
    result=run_piece(source,1536,3072,path,cutoff,schedule=rate,ages=AGES)
    finished=dict(name=name,age=result["age"],new_commands=result["commands"],
                  verification_commands=proof["commands"],seconds=result["seconds"]+proof["seconds"],
                  validation=proof,fit=result)
    save(path/"done.json",finished)
    return finished


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--cutoff",type=float,required=True)
    a=p.parse_args()
    out=artifacts("overnight-gae",expected=2<<30)
    out.mkdir()
    names=[f"{s}-{arm}" for s in DESIGN["training_seeds"] for arm in DESIGN["lambda"]]
    save(out/"registration.json",dict(jobs=names,ages=AGES,kind="gae",
         start_age=1536,started=stamp(),rate="0.000018 at 1537, linear to 0.000009 at 2048, then fixed",
         code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()))
    start=monotonic()
    with ProcessPoolExecutor(a.workers) as pool:
        jobs=list(pool.map(fit,[(n,out,a.cutoff) for n in names]))
    save(out/"complete.json",dict(results=jobs,seconds=monotonic()-start,finished=stamp()))


if __name__=="__main__":
    main()
