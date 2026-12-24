"""Follow up Cat safety practice with a matched change in intervention onsets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from statistics import fmean
import subprocess
from time import monotonic

import numpy as np

from archive_store import artifacts
from refinement.evaluation import check_physics, records
from overnight.cat import AGES, ARMS, EVENTS, PARENTS, SEEDS, earlier_tape, fit, score
from tier1.common import read, save, sha, stamp, write_csv
from tier1.lane import school

DEVELOPMENT=range(98542100,98542112)
INDEPENDENT=range(98542200,98542232)


def choose(source):
    with (source/"dev.csv").open(newline="") as f:
        baked=list(csv.DictReader(f))
    def pairs(arm,condition):
        return [r for r in baked if r["name"].partition("-")[2]==arm and r["age"]==str(AGES[-1])
                and condition(r["event"])]
    earth={a:sum(int(r["finishes"]) for r in pairs(a,lambda k:k=="earth")) for a in ARMS}
    # Fall-aware reward retains eligibility if it costs at most one whole Earth
    # finish across the two seeds. Rank eligible arms on corrected disturbed metres.
    eligible=[a for a in ARMS if earth[a]>=earth["raw"]-1]
    rank={a:fmean(float(r["corrected"]) for r in pairs(a,lambda k:k!="earth")) for a in eligible}
    return max(eligible,key=rank.__getitem__),dict(earth_finishes=earth,disturbed_mean_metres=rank)


def preflight():
    differences=0
    for seed in SEEDS:
        for episode in range(24):
            a=school("cat","T6",seed,episode)
            b=earlier_tape("cat",seed,episode)
            assert np.array_equal(a[0],b[0])
            for law in range(4):
                assert np.array_equal((a==law).sum(axis=1),(b==law).sum(axis=1))
                assert np.array_equal((a==law).sum(axis=0),(b==law).sum(axis=0))
            assert np.count_nonzero(np.diff(a,axis=0))==np.count_nonzero(np.diff(b,axis=0))
            differences+=int(not np.array_equal(a,b))
    assert differences>0
    return differences


def run(workers,cutoff):
    started=monotonic()
    src=artifacts("overnight-cat-v3")
    out=artifacts("overnight-cat-timing",expected=512<<20)
    out.mkdir()
    rule,screen=choose(src)
    parents=records(PARENTS)
    jobs=[(out,f"{s}-early",parents[p],s,rule,cutoff,"early") for s,p in zip(SEEDS,PARENTS)]
    save(out/"registration.json",dict(ages=AGES,exposure_check_changed_windows=preflight(),
         controls_registration=sha(src/"registration.json"),selection_inputs=sha(src/"dev.csv"),
         rule=rule,screen=screen,started=stamp(),parents=parents,development=list(DEVELOPMENT),
         independent=list(INDEPENDENT),timing="Earth-abnormal pairs identical, 3–5 s vs 3–11 s onsets",
         code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()))
    with ProcessPoolExecutor(workers) as pool:
        fits=list(pool.map(fit,jobs))
        def checkpoint(seed,arm,age):
            return (src/f"{seed}-{rule}" if arm=="school" else out/f"{seed}-early")/f"age-{age:03}"
        common=[a for a in AGES if all((checkpoint(s,g,a)/"complete.json").is_file()
                                      for s in SEEDS for g in ("school","early"))]
        for s in SEEDS:
            for a in common:
                x,y=(read(checkpoint(s,g,a)/"complete.json") for g in ("school","early"))
                assert x["exposure"]==y["exposure"]
        save(out/"sealed-tests.json",dict(age=common[-1],keys=list(INDEPENDENT)))
        for label,keys,ages in (("development",DEVELOPMENT,common),("independent",INDEPENDENT,common[-1:])):
            evaluate=[(parents[p],checkpoint(s,g,a)/"policy.pt",f"{s}-{g}",a,keys)
                      for s,p in zip(SEEDS,PARENTS) for g in ("school","early") for a in ages]
            raw=list(pool.map(score,evaluate))
            check_physics(raw)
            save(out/f"{label}.json",raw)
            tab=[]
            for r in raw:
                for e in EVENTS:
                    rs=[x for x in r["rows"] if x["event"]==e]
                    tab.append(dict(name=r["name"],age=r["age"],event=e,n=len(rs),
                         finishes=sum(not x["fall"] for x in rs),corrected=fmean(x["corrected"] for x in rs),
                         raw=fmean(x["metres"] for x in rs),commands=sum(x["commands"] for x in rs),
                         sha256=r["sha256"]))
            write_csv(out/f"{label}.csv",tab)
    save(out/"complete.json",dict(fits=fits,common=common,seconds=monotonic()-started,finished=stamp()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--cutoff",type=float,required=True)
    a=p.parse_args()
    run(a.workers,a.cutoff)
