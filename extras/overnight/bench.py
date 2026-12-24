"""Shared deterministic scoring and equal-opportunity checkpoint selection."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean
import subprocess
from time import monotonic

from actors import actor
from archive_store import artifacts, workspace
from athlete_audit.benchmark import ROOT, contestant
from refinement.evaluation import check_physics, earth_trial, records, summarize
from tier1.common import read, save, sha, stamp, write_csv
from tier1_improvement.earth_extensions import INITIAL, LEAP
from tier1_improvement.hurdle_gae import judge

PREVIOUS=workspace()/"athlete-refinement/extras/results/artifacts"
FIXED_GAE=workspace()/"athlete-budget-extensions/extras/results/artifacts/full-biped-gae-v1/fits"
PANELS=("ordinary","height","spacing","both")
EARTH=("Leap","length/usual0/4096","Tempo","horizon/wide/1536","memory.progressive.4114@384")
HURDLE=("Spring","horizon/wide/1536","horizon/wideShort/1536")
DEVELOPMENT=list(range(98481000,98481012))
INDEPENDENT=list(range(98482000,98482024))


def checkpoint(name,age,path,rec=None):
    return dict(name=name,age=age,path=str(path),sha256=sha(path),
                record=rec or dict(schema="tier1",body="biped",view=""))


def train_sources(kind,root,reg):
    grids={}
    for n in reg["jobs"]:
        folder=root/n
        if kind=="gae-long":
            cfg=dict(recipe=read(folder/"config.json")["cfg"])
            source=Path(reg["source"][n])
            grids[n]={}
            for age in reg["ages"]:
                p=(source if age==reg["ages"][0] else folder)/f"{age}.pt"
                if p.is_file():
                    grids[n][age]=checkpoint(n,age,p,cfg)
        elif kind=="gae":
            cfg=dict(recipe=read(folder/"config.json")["cfg"])
            grids[n]={}
            grids["fixed-"+n]={}
            for age in reg["ages"]:
                p=(FIXED_GAE/n if age==1536 else folder)/f"{age}.pt"
                q=(FIXED_GAE/n if age==1536 else PREVIOUS/"three-hour-hurdles"/n)/f"{age}.pt"
                if p.is_file():
                    grids[n][age]=checkpoint(n,age,p,cfg)
                if q.is_file():
                    grids["fixed-"+n][age]=checkpoint("fixed-"+n,age,q,cfg)
        else:
            origin=folder/"origin.json"
            receipt=read(origin) if origin.is_file() else read(folder/"done.json")["origin"]
            rec=receipt.get("parent")
            grids[n]={}
            for age in reg["ages"]:
                p=folder/f"age-{age:03}"/"policy.pt"
                if p.is_file():
                    grids[n][age]=checkpoint(n,age,p,rec)
            if kind=="a":
                control=n.replace("cell2","cell0").replace("cell3","cell1")
                grids[control]={}
                for age in reg["ages"]:
                    base = {300: INITIAL/"motor",
                            500: workspace()/"athlete-budget-extensions/extras/results/artifacts/earth-extension-a-v1",
                            750: workspace()/"athlete-budget-extensions/extras/results/artifacts/earth-extension-a-v1"}
                    p=base.get(age, PREVIOUS/"three-hour-earth-a")/control/f"age-{age:03}"/"policy.pt"
                    if p.is_file():
                        grids[control][age]=checkpoint(control,age,p)
            if kind=="leap":
                original=n.replace("low-","seed-")
                control=f"native-{original}"
                grids[control]={}
                for age in reg["ages"]:
                    if age<=150:
                        base=LEAP/original
                    elif age<=300:
                        base=workspace()/f"athlete-budget-extensions/extras/results/artifacts/earth-extension-leap-v1/{original}"
                    else:
                        base=PREVIOUS/"three-hour-earth-leap"/original
                    p=base/f"age-{age:03}"/"policy.pt"
                    if p.is_file():
                        grids[control][age]=checkpoint(control,age,p,rec)
    return grids


def score(job):
    item, keys, hurdle=job
    p=Path(item["path"])
    assert sha(p)==item["sha256"]
    r=item["record"]
    if hurdle:
        rows=[judge(p,r["recipe"],k,panel) for k in keys for panel in PANELS]
    else:
        act=contestant(r) if item["age"] is None else actor(p)
        rows=[earth_trial(act,r,k) for k in keys]
    return dict(item=item,rows=rows)


def summarize_rows(result,kind,split,role):
    return summarize(result["item"],"B" if kind.startswith("gae") else "A",split,result["rows"],role)


def run(kind,workers,output=None):
    root=artifacts("overnight-"+kind)
    out=artifacts(output or ("overnight-eval-"+kind))
    out.mkdir()
    prior=read(root/"registration.json")
    began=monotonic()
    grids=train_sources(kind,root,prior)
    hurdle=kind.startswith("gae")
    dev_keys,ind_keys=(list(range(98591000,98591012)),list(range(98591200,98591224))) if kind=="gae-long" else (DEVELOPMENT,INDEPENDENT)
    common=set.intersection(*(set(x) for x in grids.values()))
    assert common
    names=HURDLE if hurdle else EARTH
    frozen=[checkpoint(n,None,ROOT/r["path"],r) for n,r in records(names).items()]
    reg=dict(kind=kind,source=sha(root/"registration.json"),development=dev_keys,independent=ind_keys,
             common=sorted(common),started=stamp(),code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
             roster=list(grids),frozen={i["name"]:i["sha256"] for i in frozen})
    save(out/"registration.json",reg)
    with ProcessPoolExecutor(workers) as pool:
        dev=list(pool.map(score,[(i,dev_keys,hurdle) for g in grids.values() for i in g.values()]))
        check_physics(dev)
        save(out/"development.json",dev)
        curves=[summarize_rows(v,kind,"development","curve") for v in dev]
        selected=[]
        for name,g in grids.items():
            rows=[r for r in curves if r["name"]==name and r["age"] in common]
            def value(r):
                return r["finishes"], (-(r["seconds"] or float("inf")) if hurdle else r["distance"]), -r["age"]
            selected.append(g[max(rows,key=value)["age"]])
        save(out/"selection.json",selected)
        last=[g[max(common)] for g in grids.values()]
        items={(x["name"],x["age"]):x for x in [*last,*selected,*frozen]}
        independent=list(pool.map(score,[(v,ind_keys,hurdle) for v in items.values()]))
        check_physics(independent)
        save(out/"independent.json",independent)
    roles={(i["name"],i["age"]):"selected" for i in selected}
    for i in last:
        k=i["name"],i["age"]
        roles[k]="selected+last" if k in roles else "last"
    data=curves+[summarize_rows(r,kind,"independent",
              roles.get((r["item"]["name"],r["item"]["age"]),"frozen")) for r in independent]
    write_csv(out/"summary.csv",data)
    if hurdle:
        panels=[]
        for r in independent:
            for p in PANELS:
                sample=dict(item=r["item"],rows=[v for v in r["rows"] if v["panel"]==p])
                panels.append(dict(panel=p,**summarize_rows(sample,kind,"independent","panel")))
        write_csv(out/"panels.csv",panels)
    save(out/"complete.json",dict(seconds=monotonic()-began,finished=stamp(),
        commands=sum(r["commands"] for r in data),
        counts={t:sum(r["commands"] for r in data if r["split"]==t) for t in ("development","independent")},
        receipts={p.name:sha(p) for p in sorted(out.glob("*.json"))}))
    print(stamp(),kind,"independent score complete",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("kind")
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--output")
    a=p.parse_args()
    run(a.kind,a.workers,a.output)
