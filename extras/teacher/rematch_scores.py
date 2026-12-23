"""Unfiltered rematch, using all practice seeds, two control ages and fixed timing rules."""
from argparse import ArgumentParser
from functools import lru_cache
import json
from multiprocessing import get_context
from pathlib import Path
from time import process_time,monotonic

from academy.analysis import save
from academy.train import sha
from teacher import duel as d,paired,relay as r,rematch as study,sprint_score as s

DEST = s.PUBLIC/"rematch-exam"
CONTRASTS = (("late-copy","late-ppo","legal"),("late-ppd","late-ppo","legal"),
             ("early-ppd","early","net"))
METHODS = tuple(m for _,_,m in s.MARKS)


def settings(quick):
    if quick:
        return (study.p.SEED,),range(438510,438512),s.PUBLIC/"sprint"
    return study.SEEDS,study.KEYS,study.PUBLIC


@lru_cache(None)
def load(folder,quick):
    return s.load(folder) if quick else study.load(folder)


def assignments(seeds,keys):
    return [(m,"",t,k) for t in r.TASKS for k in keys for m in r.NAMES]+[
        (m,seed,t,k) for seed in seeds for t in r.TASKS for k in keys for m in METHODS]


def one(job):
    name,seed,course,key,quick = job
    start = process_time()
    _,_,folder = settings(quick)
    actors = load(folder,quick)
    label = name if quick or name in r.NAMES else f"{name}-{seed}"
    w = actors[label]
    row,(q,_,_) = r.race(key,course,lambda x:r.motor(w,x))
    return dict(method=name,rep=seed,**row,origin=r.digest(q[:1])),process_time()-start


def tables(rows,quick):
    seeds,keys,_ = settings(quick)
    base = {}
    for (method,seed,course,key),row in zip(assignments(seeds,keys),rows,strict=True):
        assert (row["method"],str(row["rep"]),row["skill"],int(row["key"]))==(method,str(seed),course,key)
        if method=="early":
            base[course,key] = row
        if method=="early-copy":
            assert dict(row,rep="",method="early")==base[course,key]
    cube = d.times(rows,seeds,keys,tuple(r.NAMES),METHODS)
    result = d.summary(rows,cube,seeds)
    result["primary"] = d.primary(cube,CONTRASTS,684201,100 if quick else 24000)
    return result


def sources(folder):
    return dict(grade=sha(Path(__file__)),exam=sha(Path(r.__file__)),fit=sha(folder/"receipt.json"),
                paired=sha(Path(paired.__file__)),analysis=sha(Path(d.__file__)),design=sha(study.RULES))


def grade(dest,quick,workers):
    begin = monotonic()
    seeds,keys,folder = settings(quick)
    load(folder,quick)
    dest.mkdir(parents=True,exist_ok=False)
    jobs = [(*j,quick) for j in assignments(seeds,keys)]
    results,cpu = [],0.
    with get_context("fork").Pool(workers) as pool:
        for i,(row,elapsed) in enumerate(pool.imap(one,jobs,chunksize=4),1):
            cpu += elapsed
            results.append(row)
            if i%128==0 or i==len(jobs):
                print(i,len(jobs),round(monotonic()-begin,2),flush=True)
    d.zip_scores(dest,results)
    for label,stats in tables(results,quick).items():
        save(dest/f"{label}.csv",stats)
    receipt = dict(n=len(results),steps=sum(z["steps"] for z in results),cpu=cpu,quick=quick,
                   seconds=monotonic()-begin,versions=sources(folder),
                   files={k.name:sha(k) for k in sorted(dest.iterdir())})
    (dest/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")


def check(dest,quick=False):
    seeds,keys,folder = settings(quick)
    load(folder,quick)
    receipt = r.read(dest/"receipt.json")
    assert receipt["quick"]==quick and receipt["versions"]==sources(folder)
    assert all(sha(dest/k)==v for k,v in receipt["files"].items())
    rows = d.unroll(dest)
    assert receipt["n"]==len(rows)==len(keys)*2*(2+8*len(seeds))
    assert receipt["steps"]==sum(int(v["steps"]) for v in rows)
    for label,stats in tables(rows,quick).items():
        s.same(dest/f"{label}.csv",stats)
    print("Confirmed",len(rows),"races. Practice assignments",seeds)
    print((dest/"primary.csv").read_text())


if __name__=="__main__":
    a = ArgumentParser()
    a.add_argument("--dest",type=Path,default=DEST)
    a.add_argument("--grade",action="store_true")
    a.add_argument("--workers",type=int,default=3)
    a.add_argument("--quick",action="store_true")
    args = a.parse_args()
    if args.grade:
        grade(args.dest,args.quick,args.workers)
    check(args.dest,args.quick)
