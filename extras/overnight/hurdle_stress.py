"""Score the original and continued hurdle specialists on wider novel layouts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean
import subprocess
from time import monotonic

import numpy as np

from archive_store import artifacts
from overnight.finalists import interval
from tier1.common import read,save,sha,stamp,write_csv
from tier1_improvement.hurdle_gae import judge

KEYS=range(98597000,98597064)
ORDER=("jitter","compress")
FROZEN={"horizon/wide/1536","Spring"}


def plan(key,protocol):
    rng=np.random.default_rng([98597,key])
    heights=rng.permutation([12,22,32])+rng.choice([-4,-2,2,4],size=3)
    if protocol=="jitter":
        gaps=7+rng.choice([-1.1,-.75,.75,1.1],size=2)
        start=6+float(rng.choice([-.9,-.6,.6,.9]))
    else:
        gaps=[float(rng.choice([5.4,5.7])),float(rng.choice([5.6,5.9]))]
        start=float(rng.choice([5.1,5.4,5.7]))
        heights+=3
    return tuple((start+float(dx),int(h)) for dx,h in zip(np.r_[0.,np.cumsum(gaps)],heights))


def uid(item):
    return item["name"] if item["study"]=="frozen" else f'{item["study"]}|{item["name"]}|{item["age"]}'


def score(work):
    item,label,keys=work
    p=Path(item["path"])
    assert sha(p)==item["sha256"]
    began=monotonic()
    rows=[judge(p,item["record"]["recipe"],k,label,plan=plan(k,label)) for k in keys]
    return dict(item=uid(item),panel=label,rows=rows,worker_seconds=monotonic()-began)


def main(workers):
    root=artifacts("overnight-finalists-v2")
    out=artifacts("overnight-hurdle-stress-v2",expected=128<<20)
    out.mkdir()
    clock=monotonic()
    registered=read(root/"registration.json")
    roster=[i for i in registered["players"] if i["category"]=="hurdle" and
            (i["study"] in ("gae","gae-long") or i["name"] in FROZEN)]
    assert FROZEN.issubset({r["name"] for r in roster})
    save(out/"registration.json",dict(keys=list(KEYS),layouts={k:{p:plan(k,p) for p in ORDER} for k in KEYS},
         roster=roster,started=stamp(),earlier_selection=sha(root/"registration.json"),
         code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()))
    with ProcessPoolExecutor(workers) as pool:
        raw=list(pool.map(score,[(item,p,KEYS[i:i+16]) for item in roster for p in ORDER for i in range(0,len(KEYS),16)]))
    save(out/"independent.json",raw)
    rows=[]
    for item in roster:
        for panel in ORDER:
            def bucket(search):
                return [r for g in raw if (g["item"],g["panel"])==(search,panel) for r in g["rows"]]
            refs=bucket("horizon/wide/1536")
            rs=bucket(uid(item))
            assert len(rs)==len(refs)==len(KEYS)
            assert all((x["key"],x["physics"])==(y["key"],y["physics"]) for x,y in zip(rs,refs))
            ahead,lo,hi=interval([x["legal"] for x in rs],[y["legal"] for y in refs])
            common=[x["time"]-y["time"] for x,y in zip(rs,refs) if x["legal"] and y["legal"]]
            rows.append(dict(name=item["name"],study=item["study"],age=item["age"],panel=panel,n=len(rs),
                       finishes=sum(x["legal"] for x in rs),delta=100*ahead,low=100*lo,high=100*hi,
                       joint_legal=len(common),paired_seconds=fmean(common) if common else None,
                       contacts=sum(x["hit"] for x in rs),falls=sum(x["fall"] for x in rs),
                       commands=sum(x["commands"] for x in rs),checkpoint=item["sha256"]))
    write_csv(out/"independent.csv",rows)
    save(out/"complete.json",dict(seconds=monotonic()-clock,worker_seconds=sum(x["worker_seconds"] for x in raw),
         commands=sum(r["commands"] for r in rows),finished=stamp()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=6)
    a=p.parse_args()
    main(a.workers)
