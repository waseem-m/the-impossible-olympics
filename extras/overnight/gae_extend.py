"""Matched continuation of both B schedules when late development curves justify it."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from statistics import fmean
import subprocess
from time import monotonic

from archive_store import artifacts,workspace
from refinement.hurdles import run_piece
from tier1.common import read,save,sha,stamp

GRID=(3072,3328,3584,3840,4096)
CUTOFF_GRID=(2048,2304,2816,3072)
PREVIOUS=workspace()/"athlete-refinement/extras/results/artifacts/three-hour-hurdles"


def assessment(evaluation,names):
    with (evaluation/"summary.csv").open(newline="") as f:
        dev={(r["name"],int(r["age"])):r for r in csv.DictReader(f) if r["split"]=="development"}
    result={}
    for n in names:
        values=[float(dev[n,a]["finishes"])/int(dev[n,a]["n"]) for a in CUTOFF_GRID]
        family="fixed" if n.startswith("fixed-") else "reheat"
        result.setdefault(family,{})[n]=fmean(values[-2:])-fmean(values[:2])
    pass_gate=any(fmean(d.values())>=.04 and sum(v>=.04 for v in d.values())>=2 for d in result.values())
    return result,pass_gate


def fit(job):
    name,source,out,cutoff=job
    clock=monotonic()
    target=out/name
    target.mkdir()
    save(target/"config.json",read(source/"config.json"))
    check=run_piece(source,2816,3072,target,float("inf"),validation=True,continuation_validation=True)
    save(target/"resume-validation.json",check)
    print(stamp(),name,"state and optimizer replay verified",check["seconds"],flush=True)
    trained=run_piece(source,3072,GRID[-1],target,cutoff,ages=GRID)
    receipt=dict(name=name,age=trained["age"],new_commands=trained["commands"],
            verification_commands=check["commands"], verification=check,fit=trained,
            complete=trained["age"]==GRID[-1],seconds=monotonic()-clock)
    save(target/"done.json",receipt)
    return receipt


def main(workers,cutoff):
    out=artifacts("overnight-gae-long",expected=5<<30)
    out.mkdir()
    start=monotonic()
    prior=artifacts("overnight-gae")
    eval=artifacts("overnight-eval-gae")
    names=read(prior/"registration.json")["jobs"]
    root={n:prior/n for n in names}
    root.update({"fixed-"+n:PREVIOUS/n for n in names})
    scores,advance=assessment(eval,list(root))
    save(out/"registration.json",dict(jobs=list(root),ages=GRID,source={n:str(p) for n,p in root.items()},
        curve_input=sha(eval/"development.json"),late_changes=scores,gate=advance,
        rule="Continue all 12 when either schedule improves at least four percentage points on average "
             "and in at least two careers, comparing mean of updates 2816/3072 with 2048/2304",
        rate=.000009,setup="Exact update 2816→3072 replay including PPO tensors, Adam, RNG and MuJoCo",
        code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),started=stamp()))
    if not advance:
        save(out/"complete.json",dict(advanced=False,seconds=monotonic()-start,finished=stamp()))
        return
    with ProcessPoolExecutor(workers) as pool:
        fit_results=list(pool.map(fit,[(n,p,out,cutoff) for n,p in root.items()]))
    save(out/"complete.json",dict(advanced=True,results=fit_results,seconds=monotonic()-start,finished=stamp()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=12)
    p.add_argument("--cutoff",type=float,required=True)
    a=p.parse_args()
    main(a.workers,a.cutoff)
