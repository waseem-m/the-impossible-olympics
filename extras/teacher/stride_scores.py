"""Fresh courses for single-output students, including full-clock and parameter-matched controls."""
from argparse import ArgumentParser
from functools import lru_cache
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic,process_time

import numpy as np

from academy.analysis import save
from academy.environment import start_state
from academy.train import sha
from teacher import duel as d,last_stride as step,overtime as study,paired,relay as r,sprint_score as s

DEST = s.PUBLIC/"stride-exam"
SCREEN = s.PUBLIC/"gain-screen"
FIXED = ("early","late","half",step.GUIDE,"transplant")


def settings(quick):
    if quick:
        return (0,),range(438510,438512)
    return study.SETS,study.KEYS


def select():
    rates = [v for v in r.rows(SCREEN/"choice.csv") if int(v["choose"])]
    assert len(rates)<=1
    return study.SCALE[rates[0]["method"]] if rates else None


def experiment(factor):
    return (("student","early","net"),("student","transplant","net"),
            ("gain" if factor else "student",step.GUIDE,"net"))


def ordering(seeds,factor):
    names = ("student","gain") if factor else ("student",)
    return {**{m:(m,"") for m in FIXED},**{
        f"{m}-{j}":(m,j) for j in seeds for m in names}}


@lru_cache(None)
def load(folder,origin,quick):
    weights = step.restore(folder,origin,quick)
    factor = select()
    pupils = {"transplant":study.transplant()}
    for j,w in weights.items():
        pupils[f"student-{j}"] = w
        if factor:
            pupils[f"gain-{j}"] = study.gain(w,factor)
    order = ordering(tuple(weights),factor)
    assert tuple(pupils)==tuple(order)[4:]
    return pupils,order


def reset(key):
    # Include both configuration and velocity. study.paired checks phase equality and the pose at reset.
    return r.digest(np.stack(start_state(key)))


def one(job):
    folder,origin,quick,task,key = job
    start = process_time()
    learners,order = load(folder,origin,quick)
    rows = study.paired(learners,tuple(order),task,key)
    out = []
    for row in rows:
        name,j = order[row["method"]]
        out.append(dict(row,method=name,rep=j,origin=reset(key)))
    return out,process_time()-start


def tables(rows,quick):
    factor = select()
    seeds,keys = settings(quick)
    methods = ordering(seeds,factor)
    expected = ((name,j,task,k) for task in r.TASKS for k in keys for name,j in methods.values())
    for row,(name,j,t,k) in zip(rows,expected,strict=True):
        assert (row["method"],str(row["rep"]),row["skill"],int(row["key"]))==(name,str(j),t,k)
        assert row["origin"]==reset(k)
        count = 0 if name in ("early","half","late") else min(step.f.TICK,int(row["steps"]))
        assert int(row["matching"])==count
    cube = d.times(rows,seeds,keys,FIXED,("student","gain") if factor else ("student",))
    answer = d.summary(rows,cube,seeds)
    answer["primary"] = d.primary(cube,experiment(factor),731690,100 if quick else 24000)
    return answer


def versions(folder):
    return dict(grade=sha(Path(__file__)),selector=sha(SCREEN/"receipt.json"),fit=sha(folder/"receipt.json"),
                paired=sha(Path(paired.__file__)),analysis=sha(Path(d.__file__)),design=sha(study.RULES))


def grade(folder,origin,dest,quick,workers):
    begin = monotonic()
    study.check(SCREEN,"screen")
    seeds,keys = settings(quick)
    load(folder,origin,quick)
    dest.mkdir(parents=True,exist_ok=False)
    jobs = [(folder,origin,quick,t,k) for t in r.TASKS for k in keys]
    results,cpu = [],0.
    with get_context("fork").Pool(workers) as pool:
        for i,(rows,elapsed) in enumerate(pool.imap(one,jobs),1):
            cpu += elapsed
            results.extend(rows)
            if i%4==0 or i==len(jobs):
                print(i,len(jobs),len(results),round(monotonic()-begin,2),flush=True)
    d.zip_scores(dest,results)
    for key,stats in tables(results,quick).items():
        save(dest/f"{key}.csv",stats)
    receipt = dict(n=len(results),steps=sum(z["steps"] for z in results),cpu=cpu,quick=quick,
                   seconds=monotonic()-begin,versions=versions(folder),factor=select(),
                   files={k.name:sha(k) for k in sorted(dest.iterdir())})
    (dest/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")


def check(folder,origin,dest,quick=False):
    study.check(SCREEN,"screen")
    seeds,keys = settings(quick)
    load(folder,origin,quick)
    receipt = r.read(dest/"receipt.json")
    assert receipt["quick"]==quick and receipt["versions"]==versions(folder) and receipt["factor"]==select()
    assert all(sha(dest/k)==v for k,v in receipt["files"].items())
    rows = d.unroll(dest)
    assert receipt["n"]==len(rows)==len(keys)*2*len(ordering(seeds,select()))
    assert receipt["steps"]==sum(int(v["steps"]) for v in rows)
    for label,stats in tables(rows,quick).items():
        s.same(dest/f"{label}.csv",stats)
    print("Confirmed",len(rows),"races. Practice sets",seeds)
    print((dest/"primary.csv").read_text())


if __name__=="__main__":
    a = ArgumentParser()
    a.add_argument("--src",type=Path,default=step.PUBLIC)
    a.add_argument("--origin",type=Path,default=s.PUBLIC/"hand")
    a.add_argument("--dest",type=Path,default=DEST)
    a.add_argument("--grade",action="store_true")
    a.add_argument("--workers",type=int,default=3)
    a.add_argument("--quick",action="store_true")
    args = a.parse_args()
    if args.grade:
        grade(args.src,args.origin,args.dest,args.quick,args.workers)
    check(args.src,args.origin,args.dest,args.quick)
