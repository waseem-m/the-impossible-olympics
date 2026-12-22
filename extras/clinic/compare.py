"""Grade the extra-sensor PPO and assisted pilots. No access to other exams."""
import argparse
import csv
from collections import defaultdict
from dataclasses import asdict
from functools import lru_cache
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from academy.analysis import save
from academy.exam import trial
from academy.projection import Students
from academy.train import SLOT,BATCH,sha
from clinic import adviser as ad, approach as ap, sight, visitors
from clinic.train import PARENTS, Recipe, name

PROBES = {"adviser":ad.CONDITIONS, "approach":ap.ARMS}
torch.set_num_threads(1)


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def check_fit(folder,study,arm,student,proof,marks,testing):
    meta = json.loads((folder/"setup.json").read_text())
    done = json.loads((folder/"complete.json").read_text())
    assert done["setup"]==sha(folder/"setup.json")
    assert done["log"]==sha(folder/"progress.csv")
    assert meta["proof"]==proof and meta["parent"]==proof["seed"] and meta["source"]==proof["arm"]
    s = meta["parent"]
    assert folder.name==name(meta["source"],s,arm)
    assert meta["arm"]==arm and meta["inputs"]==sight.WIDTH and meta["marks"]==list(marks)
    assert set(done["marks"])=={str(k) for k in marks}
    for k,h in done["marks"].items():
        assert sha(folder/(k+".pt"))==h
    logs = table(folder/"progress.csv")
    assert len(logs)==marks[-1] and done["seconds"]>0 and done["cpu"]>0
    if study=="adviser":
        method,view = ad.CONDITIONS[arm]
        assert meta["method"]==method and meta["teacher"]==sight.visitor()["sha256"]
        assert done["steps"]==done["queries"]==ad.ROWS*len(logs)
        assert done["optimizer"]==ad.STEPS*len(logs)
        assert meta["hashes"]==ad.files()
        gen = np.random.default_rng([147889,s])
        for k,r in enumerate(logs,1):
            portion = ad.mix(method,k)
            assert k==int(r["round"]) and float(r["rate"])==ad.rate(k)
            assert float(r["teacher_p"])==portion
            coin = np.random.default_rng([82128,s,k]).random(ad.ROWS)
            assert int(r["teacher_actions"])==int((coin<portion).sum())
            assert r["samples"]==sha256(ad.indices(gen,k).numpy().tobytes()).hexdigest()
            assert np.isfinite([float(r["mse"]),float(r["norm"])]).all()
            for j in range(int(r["starts"])):
                assert ad.start(s,k,j) not in testing
    elif study=="approach":
        view,line = ap.ARMS[arm]
        assert meta["line"]==line and meta["recipe"]==asdict(Recipe())
        assert meta["seed"]==meta["settings"]["seed"]==ap.OFFSET+s
        assert meta["hashes"]==ap.files() and meta["settings"]["n_epochs"]==7
        assert done["steps"]==SLOT*len(logs)==BATCH*done["updates"]
        assert done["optimizer"]==56*done["updates"]
        assert [int(r["slot"]) for r in logs]==list(range(1,len(logs)+1))
    else:
        raise ValueError(study)
    assert meta["mode"]==view
    # Prove that padding the first layer cannot change the student or reveal extra information.
    parent = torch.load(student,map_location="cpu",weights_only=True)
    fresh = torch.load(folder/"0.pt",map_location="cpu",weights_only=True)
    for n in sight.KEYS:
        actual = fresh[n]
        if n==sight.FIRST:
            assert torch.count_nonzero(actual[:,sight.BASE:])==0
            actual = actual[:,:sight.BASE]
        assert torch.equal(parent[n],actual)
    done["snapshots"] = done.pop("marks")
    return dict(**meta,**done),logs


@lru_cache(16)
def policy(path):
    return sight.predict(path)


def runtrack(job):
    parent,arm,k,mode,file,unit,key = job
    if arm=="Spring":
        r,_ = visitors.integrate(sight.visitor(),key)
        for n in ("visitor","denominator","masked","width","changed"):
            r.pop(n)
    else:
        r,_,_ = sight.race(mode,policy(file),key)
    assert r["key"]==key
    assert bool(r["success"])==(r["status"]=="pass")
    return dict(parent=parent,arm=arm,mark=k,extra=unit*k,**r)


def inspect(folder,study,students,arms,marks,keys,source="academy"):
    jobs,receipts,history = [],[],[]
    size = ad.ROWS if study=="adviser" else SLOT
    for s in students:
        controls,labels,pairs = [],[],[]
        with Students(seed=s) as group:
            orig,proof = group.source(source,128)
            for key in keys[:1]:
                r,b,e = trial(orig,"race",key)
                controls.append((r,b,e.trace[:r["stop"]+1].copy()))
            for a in arms:
                directory = folder/name(source,s,a)
                receipt,logs = check_fit(directory,study,a,orig,proof,marks,keys)
                receipts.append(receipt)
                mode = receipt["mode"]
                history.extend(dict(parent=s,arm=a,**r) for r in logs)
                if study=="adviser":
                    pairs.append([row["samples"] for row in logs])
                    labels.append([r["labels"] for r in logs] if receipt["method"]=="demo"
                                  else [logs[0]["labels"]])
                else:
                    pairs.append([receipt[n] for n in ("critic","stream","settings")])
                for m in marks:
                    file = directory/f"{m}.pt"
                    if m==0:
                        # All arms get the same scalar forward path on a previously unseen key.
                        new,b,q = sight.race(mode,policy(file),keys[0])
                        old,bs,qs = controls[0]
                        assert {name:new[name] for name in old}==old and b==bs
                        np.testing.assert_array_equal(q,qs)
                        if a!=arms[0]:
                            continue
                    jobs.extend((s,a if m else "frozen",m,mode,file,size,key) for key in keys)
        assert all(p==pairs[0] for p in pairs)
        if labels:
            assert len({d[0] for d in labels})==1
            fixed = [d for d in labels if len(d)>1]
            assert all(d==fixed[0] for d in fixed)
    jobs.extend((0,"Spring",0,"teacher",None,0,key) for key in keys)
    return jobs,receipts,history


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[int(r["parent"]),r["arm"],int(r["mark"]),int(r["extra"])].append(r)
    result = []
    for (s,a,k,u),g in groups.items():
        def col(field):
            return np.array([-1. if r[field] in ("",None) else float(r[field]) for r in g])
        passes = col("success").astype(bool)
        prefix = col("prefix")
        assert len(set(col("key")))==len(g)
        assert np.array_equal(passes,(prefix==3)&(col("fall")<0)&(col("finish")>=0))
        result.append(dict(parent=s,arm=a,mark=k,extra=u,n=len(g),legal=passes.sum(),
                           one=(prefix>=1).sum(),two=(prefix>=2).sum(),three=(prefix>=3).sum(),
                           prefix=int(prefix.sum()),hit=(col("hit")>=0).sum(),fall=(col("fall")>=0).sum(),
                           metres=round(col("metres").mean(),4),
                           time=round(col("finish")[passes].mean()/500,4) if passes.any() else ""))
    return result


def grade(root,dest,study,workers,students=PARENTS,arms=None,keys=ap.STARTS,marks=None):
    if not arms:
        arms = tuple(PROBES[study])
    if not marks:
        marks = ad.MARKS if study=="adviser" else ap.MARKS
    jobs,checks,history = inspect(root,study,students,arms,marks,keys)
    dest.mkdir(parents=True,exist_ok=False)
    (dest/"lineages.json").write_text(json.dumps(checks,indent=2)+"\n")
    save(dest/"progress.csv",history)
    rows = []
    with get_context("fork").Pool(workers) as pool:
        for i,row in enumerate(pool.imap(runtrack,jobs,chunksize=3),1):
            rows.append(row)
            if i%len(keys)==0:
                g = summarize(rows[-len(keys):])[0]
                print(i,len(jobs),g["parent"],g["arm"],g["mark"],g["legal"],g["prefix"],flush=True)
    save(dest/"starts.csv",rows)
    # Compare the whole set of controls to independent Academy replays.
    for s in students:
        with Students(seed=s) as group:
            path,_ = group.source("academy",128)
            frozen = [r for r in rows if r["parent"]==s and r["arm"]=="frozen"]
            assert [r["key"] for r in frozen]==list(keys)
            for new in frozen:
                old,_,e = trial(path,"race",new["key"])
                assert old=={n:new[n] for n in old}
                assert new["trace"]==sha256(e.trace[:old["stop"]+1].tobytes()).hexdigest()
    save(dest/"summary.csv",summarize(rows))
    assert summarize(table(dest/"starts.csv"))==summarize(rows)
    lock = dict(keys=list(keys),study=study,parents=list(students),arms=list(arms),marks=list(marks),
                files={p.name:sha(p) for p in sorted(dest.iterdir())},referee=sha(Path(__file__)))
    (dest/"receipt.json").write_text(json.dumps(lock,indent=2)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("study",choices=PROBES)
    p.add_argument("root",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--preview",action="store_true")
    args = p.parse_args()
    grade(args.root,args.dest,args.study,args.workers,students=PARENTS[:1] if args.preview else PARENTS)
