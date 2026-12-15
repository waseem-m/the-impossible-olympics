"""Evaluate a declared walker (path to policy, config) and rank only on development keys."""
import csv
import json
from itertools import groupby
from multiprocessing import get_context
from pathlib import Path
import numpy as np

from actors import actor
from walk import REF, BASE, SHORT, VALID, TEST, trial
from batch import records, dump, write_json, read
from protocol import digest
from results import avg, table, reduce_rows

TARGETS=("finish","goal","metres","seconds","changes","late","sustained","lead_right","onefoot","score8","clip")


def describe(rows):
    return dict(n=len(rows),**{key:avg(rows,key) for key in TARGETS},
        median_m=np.median([float(r["metres"]) for r in rows]),
        median_changes=np.median([float(r["changes"]) for r in rows]),
        median_sustained=np.median([float(r["sustained"]) for r in rows]),
        median_balance=np.median([min(float(r["lead_right"]),1-float(r["lead_right"])) for r in rows]),
        median_slip=np.median([float(r["slip"]) for r in rows if r.get("slip") not in (None,"")])
            if any(r.get("slip") not in (None,"") for r in rows) else "")


def order(r):
    return tuple(-r[k] for k in ("goal","finish","metres","median_sustained","median_balance"))+(r["round"],)


def candidates(family):
    data=[]
    for f in sorted((BASE/family).glob("*/check.csv")):
        for ix,rows in groupby(records(f),lambda r:int(r["round"])):
            part=list(rows)
            if len(part)==len(SHORT):
                data.append(dict(name=str(f.parent.relative_to(BASE)),round=ix,**describe(part)))
    return data


def checkpoint(name,epoch):
    if name in ("upright","alternating"):
        return REF/(name+".pt"),{"survival":3. if name=="upright" else 1.}
    if name=="shared":
        return REF.parent/"legs"/"training"/f"{epoch}.pt",{"survival":3.}
    if name in ("noise1","noise2"):
        return REF.parent/"partner"/name/f"{epoch}.pt",{"survival":3.}
    return BASE/name/f"{epoch}.pt",read(BASE/name/"config.json")["cfg"]


def rollout(job):
    name,epoch,key=job
    path,cfg=checkpoint(name,epoch)
    if name=="shared":
        from leg_policy import load_pair
        infer=load_pair(path)
    elif name in ("noise1","noise2"):
        from partner_policy import paired
        infer=paired(path)
    else:
        infer=actor(path)
    return dict(name=name,round=epoch,**trial(infer,cfg,key,detail=True))


def test_group(items,keys,folder,workers=8):
    """Use only a disjoint output directory. Lock candidate list before testing."""
    assert len(items)==len(set(items))
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    lock=dict(candidates=[dict(name=n,round=i,sha=digest(checkpoint(n,i)[0])) for n,i in items],keys=list(keys))
    write_json(folder/"policies.json",lock)
    dest=folder/"results.csv"
    if not dest.exists():
        todo=[(n,i,k) for n,i in items for k in keys]
        with get_context("fork").Pool(workers) as pool:
            data=[]
            for i,row in enumerate(pool.imap(rollout,todo,chunksize=5),1):
                data.append(row)
                if i%50==0:
                    print(folder.name,i,'of',len(todo),'races verified',flush=True)
        dump(dest,data)
    data=records(dest)
    assert [(r["name"],int(r["round"]),int(r["key"])) for r in data]==[(n,i,k) for n,i in items for k in keys]
    stats=[]
    for name,i in items:
        rows=[r for r in data if r["name"]==name and int(r["round"])==i]
        assert len(rows)==len(keys)
        summary=dict(name=name,round=i,**describe(rows))
        stats.append(summary)
    stats.sort(key=order)
    if not (folder/"summary.csv").exists():
        dump(folder/"summary.csv",stats)
    for r in stats:
        print(r["name"],r["round"],"finished, goal, mean m, mean changes, median sustained",
              np.round([r["finish"],r["goal"],r["metres"],r["changes"],r["median_sustained"]],3))
    return stats


def shortlist(family,n=2,keys=VALID,workers=8):
    data=candidates(family)
    assert data
    names=sorted({r["name"] for r in data})
    pool=[]
    for name in names:
        assert (BASE/name/"done.json").exists()
        group=sorted([r for r in data if r["name"]==name],key=order)
        pool.extend((name,r["round"]) for r in group[:n])
    table("walker_"+family,data)
    return test_group(pool,keys,BASE/("validate_"+family),workers)


if __name__=="__main__":
    import sys
    for family in sys.argv[1:]:
        data=candidates(family)
        for name in sorted({r["name"] for r in data}):
            part=[r for r in data if r["name"]==name]
            best=sorted(part,key=order)[0]
            print(name,"latest",part[-1]["round"],"best",best["round"],"finish, goal, m, leads, sustained",
                  np.round([best[k] for k in ("finish","goal","metres","changes","median_sustained")],2))
