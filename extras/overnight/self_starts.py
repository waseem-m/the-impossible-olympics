"""Separate access to near-hurdle states from the choice of who made those states."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import subprocess
from time import monotonic

from archive_store import artifacts
from athlete_audit.benchmark import ROOT
from overnight.hurdle_access import DONORS,PARENT,SEEDS,collect,fit,score
from refinement.evaluation import check_physics,records,summarize
from tier1.common import read,safe_write,save,sha,stamp,write_csv
from tier1.obstacles import PANEL

BANK=range(98563000,98563072)
DEV=range(98563100,98563112)
TEST=range(98563200,98563224)
AGES=(0,128,384,768)


def build(job):
    key,parent,donor=job
    own,spent,proof=collect(key,parent,parent["recipe"])
    borrowed,more,checks=collect(key,donor,parent["recipe"])
    included=sorted(set(own)&set(borrowed))
    for mode in included:
        a,b=own[mode],borrowed[mode]
        assert a["key"]==b["key"]==key and a["panel"]==b["panel"]
        assert a["start"]==b["start"] and a["physics"]==b["physics"]
    return {m:own[m] for m in included},{m:borrowed[m] for m in included},spent+more,proof+checks


def run(workers,cutoff):
    parent_source=artifacts("overnight-hurdle-access-v4")
    out=artifacts("overnight-self-starts",expected=768<<20)
    out.mkdir()
    clock=monotonic()
    prior=read(parent_source/"registration.json")
    parent=prior["jobs"][0]["parent"]
    assert parent["name"]==PARENT
    teachers=records(DONORS)
    schemes=("self","borrowed")
    save(out/"registration.json",dict(source=sha(parent_source/"registration.json"),
         parent=parent,donors=teachers,banks=schemes,seeds=SEEDS,bank=list(BANK),ages=AGES,
         development=list(DEV),independent=list(TEST),started=stamp(),
         design="Same fresh bank keys, course and reset skill. Use the intersection of pre-cue and "
                "later verified first-bar-legal support. Prefix source is the only sampled-start change. "
                "No imitated commands or rewards enter PPO. Reuse the exact same whole-start control.",
         code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()))
    banks={tag:dict(approach=[],landing=[]) for tag in schemes}
    with ProcessPoolExecutor(workers) as pool:
        jobs=[(k,parent,teachers[DONORS[i//36]]) for i,k in enumerate(BANK)]
        cases=list(pool.map(build,jobs))
    for child,other,*_ in cases:
        for tag,group in zip(schemes,(child,other)):
            for lesson,r in group.items():
                banks[tag][lesson].append(r)
    assert min(len(examples) for b in banks.values() for examples in b.values())>=12
    import torch
    safe_write(out/"banks.pt",lambda f:torch.save(banks,f))
    save(out/"bank.json",dict(checkpoint=sha(out/"banks.pt"),counts={k:len(v) for k,v in banks["self"].items()},
                    collection_and_replay_commands=sum(x[2] for x in cases),verification_commands=sum(x[3] for x in cases)))
    fits=[]
    with ProcessPoolExecutor(workers) as pool:
        pending=[]
        for tag in schemes:
            root=out/tag
            root.mkdir()
            pending.extend(pool.submit(partial(fit,ages=AGES),
                (root,dict(seed=s,arm="mixed",parent=parent),banks[tag],cutoff)) for s in SEEDS)
        fits=[worker.result() for worker in pending]
        def path(tag,s,age):
            p=parent_source/f"{s}-whole" if tag=="whole" else out/tag/f"{s}-mixed"
            return p/f"age-{age:04}"/"policy.pt"
        age_grid=[a for a in AGES if all(path(g,s,a).is_file() for g in ("whole",*schemes) for s in SEEDS)]
        save(out/"sealed-tests.json",dict(age=age_grid[-1],keys=list(TEST)))
        for split,keys,grid in (("development",DEV,age_grid),("independent",TEST,age_grid[-1:])):
            jobs=[(f"{s}-{g}",a,path(g,s,a),parent,keys)
                  for g in ("whole",*schemes) for s in SEEDS for a in grid]
            jobs.extend((n,None,ROOT/r["path"],r,keys) for n,r in teachers.items())
            raw=list(pool.map(score,jobs))
            check_physics(raw)
            save(out/f"{split}.json",raw)
            rows=[]
            for g in raw:
                for panel in (*PANEL,"pooled"):
                    data=[r for r in g["rows"] if panel=="pooled" or r["panel"]==panel]
                    item=dict(name=g["name"],age=g["age"],sha256=g["sha256"])
                    summary=summarize(item,"B",split,data,"fixed")
                    rows.append(dict(**summary,panel=panel))
            write_csv(out/f"{split}.csv",rows)
    save(out/"complete.json",dict(fits=fits,ages=age_grid,seconds=monotonic()-clock,finished=stamp()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--cutoff",type=float,required=True)
    a=p.parse_args()
    run(a.workers,a.cutoff)
