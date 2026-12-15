"""Run named stages in order. Each trial has an immutable directory and a completion marker."""
import argparse
from collections import defaultdict
import csv
import json
from multiprocessing import get_context
from pathlib import Path
import traceback
import time

import numpy as np
import torch as th
from arena import Race
from train import action
from protocol import DATA, CAMPS, METHODS, GRIDS, SEEDS, starts, courses, digest, check
from learning import run, build, weights


def write_json(file, value):
    s=json.dumps(value,indent=2,allow_nan=False)+"\n"
    if file.exists():
        assert file.read_text()==s
    else:
        with file.open("x") as f:
            f.write(s)


def dump(file, rows):
    with file.open("x",newline="") as f:
        out=csv.DictWriter(f,fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)


def read(file):
    return json.loads(file.read_text())


def records(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def location(phase, seed, camp, method="PPO", setting=None):
    key=f"{method}{setting}" if setting is not None else method
    return DATA/phase/key/f"{seed}_{camp}"


def instantiate(path, epoch):
    c=read(path/"network.json" if (path/"network.json").exists() else path/"config.json")
    m=build(*[c[k] for k in ("camp","seed","method","rate","width")],explore=c.get("explore"),
            component=c.get("component"))
    assert c==json.loads(json.dumps(m.config))
    m.policy.load_state_dict(th.load(path/f"{epoch}.pt",weights_only=True,map_location="cpu"))
    m.env.close()
    m.policy.eval()
    if epoch==read(path/"done.json")["rounds"]:
        assert weights(m.policy)==read(path/"done.json")["final"]
    return m.policy


def jobs(phase):
    if phase=="study":
        configs=[("PPO",read(DATA/"advance"/"choice.json")["PPO"])]
    elif phase=="compare":
        selected=read(DATA/"screen"/"choice.json")
        configs=[(m,selected[m]) for m in METHODS]
    elif phase=="advance":
        configs=[("PPO",i) for i in read(DATA/"grid"/"choice.json")["advance"]]
    else:
        configs=[(m,i) for m in (METHODS if phase=="screen" else ["PPO"]) for i in range(4)]
    group="grid" if phase=="advance" else phase
    camps=CAMPS if phase=="study" else CAMPS[1:] if group=="grid" else ["Jolt"]
    for seed in SEEDS[group]:
        for m,i in configs:
            for camp in camps:
                path=location(phase,seed,camp,m,i if phase in ("grid","advance","screen") else None)
                old=location("grid",seed,camp,m,i) if phase=="advance" else None
                until=dict(grid=256,advance=512,screen=256,study=1024,compare=512)[phase]
                yield dict(path=path,camp=camp,seed=seed,method=m,until=until,rate=GRIDS[m][i][0],
                           width=GRIDS[m][i][1],resume=old,keep=phase=="grid")


def train_job(kwargs):
    folder=kwargs["path"]
    try:
        if (folder/"done.json").exists():
            cfg=read(folder/"config.json")
            assert all(cfg[k]==kwargs[k] for k in ["method","camp","seed","rate","width"])
            assert all(cfg.get(k)==kwargs.get(k) for k in ("component","explore"))
            assert read(folder/"done.json")["rounds"]==kwargs["until"]
            return True
        print("training",folder.relative_to(DATA),flush=True)
        result=run(**kwargs)
        print("trained",folder.relative_to(DATA),round(result["wall"],2),"s",flush=True)
        return True
    except Exception:
        print(folder, traceback.format_exc(),flush=True)
        return False


def validate_job(job):
    folder, group, epochs=job
    keys=starts(group) if isinstance(group,str) else tuple(group)
    for i in epochs:
        if (folder/f"val{i}.csv").exists():
            assert len(records(folder/f"val{i}.csv"))==len(keys)*10
            continue
        p=instantiate(folder,i)
        e=Race()
        rows=[]
        for start,a,b in keys:
            for track,tape in courses(a,b):
                obs,_=e.reset(seed=start,options=dict(tape=tape))
                inv,sat,drag=0,0,0
                ids=[e.model.geom(k).id for k in ("head","torso")]
                for _ in range(256):
                    u=action(p,obs)
                    sat+=np.count_nonzero(abs(u)>=1.)
                    obs,_,done,_,_=e.step(u)
                    inv+=int(np.cos(e.data.qpos[2])<0.)
                    drag+=int(any(geom in e.data.contact.geom for geom in ids))
                assert done and np.isfinite(e.last[2]) and np.array_equal(e.last[0],tape)
                rows.append(dict(start=start,a=a,b=b,track=track,metres=e.last[2],inverted_s=inv*.05,
                                 torso_head_s=drag*.05,bounded=sat/1536))
        e.close()
        dump(folder/f"val{i}.csv",rows)
    return str(folder.relative_to(DATA))


def score(path,epoch):
    rows=records(path/f"val{epoch}.csv")
    by=defaultdict(list)
    for r in rows:
        by[r["track"]].append(float(r["metres"]))
    fixed,changed=[float(np.mean([np.mean(v) for k,v in by.items() if (k[0]==k[1])==same]))
                   for same in (True,False)]
    assert len(by)==10 and len(set(map(len,by.values())))==1
    return dict(fixed=fixed,changed=changed,score=(fixed+changed)/2,
                **{k:float(np.mean([float(r[k]) for r in rows])) for k in ("inverted_s","bounded","torso_head_s")})


def verify_trials(phase, tasks):
    checks=defaultdict(set)
    for job in tasks:
        cfg=read(job["path"]/"config.json")
        r=read(job["path"]/"done.json")
        seed,camp=cfg["seed"],cfg["camp"]
        checks[seed,"weights"].add(cfg["init"])
        checks[seed,"poses"].add(r["poses"])
        checks[seed,camp,"worlds"].add(r["worlds"])
        if camp!="Blitz":
            checks[seed,"initial_worlds"].add(r["initial_worlds"])
        assert r["rounds"]==job["until"]
    assert all(len(v)==1 for v in checks.values())
    write_json(DATA/phase/"audit.json",{" ".join(map(str,k)):next(iter(v)) for k,v in checks.items()})


def select(phase,tasks):
    results=[]
    for job in tasks:
        i=GRIDS[job["method"]].index((job["rate"],job["width"]))
        results.append(dict(setting=i,**{k:job[k] for k in ("method","camp","rate","width","seed","until")},
                            **score(job["path"],job["until"])))
    winners={}
    summary=[]
    for m in sorted({r["method"] for r in results}):
        ranking=[]
        for i in sorted({r["setting"] for r in results if r["method"]==m}):
            trials=[r for r in results if r["method"]==m and r["setting"]==i]
            vals=[np.mean([r["score"] for r in trials if r["seed"]==s]) for s in sorted({r["seed"] for r in trials})]
            assert len(vals)==2 and np.isfinite(vals).all()
            rate,width=GRIDS[m][i]
            ranking.append((-float(np.mean(vals)),float(np.std(vals)),rate,width,i))
        for rank,(neg,sd,r,c,i) in enumerate(sorted(ranking),1):
            summary.append(dict(method=m,setting=i,rank=rank,rate=r,width=c,score=-neg,sd=sd))
        if phase=="grid":
            winners["advance"]=[z[-1] for z in sorted(ranking)[:2]]
        else:
            winners[m]=min(ranking)[-1]
    for name,rows in (("trials",results),("summary",summary)):
        file=DATA/phase/(name+".csv")
        if not file.exists():
            dump(file,rows)
    write_json(DATA/phase/"choice.json",winners)
    print((DATA/phase/"summary.csv").read_text(),winners)


def execute(phase,workers):
    check()
    if phase in ("study","compare"):
        src=DATA/("advance" if phase=="study" else "screen")
        write_json(src/"freeze.json",{p.name:digest(p) for p in
                    [src/"choice.json",src/"summary.csv",src/"trials.csv",src/"audit.json"]})
    tasks=list(jobs(phase))
    with get_context("fork").Pool(min(workers,len(tasks))) as pool:
        ok=list(pool.imap_unordered(train_job,tasks))
        if not all(ok):
            raise RuntimeError("Inspect failed trials. Preserve files and investigate before selection.")
        verify_trials(phase,tasks)
        if phase!="study":
            group="grid" if phase=="advance" else phase
            epochs=(0,64,128,256,384,512) if phase=="compare" else [tasks[0]["until"]]
            for path in pool.imap_unordered(validate_job,[(r["path"],group,epochs) for r in tasks]):
                print("evaluated",path,flush=True)
            if phase!="compare":
                select(phase,tasks)
    print("complete",phase,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=["grid","advance","study","screen","compare"],nargs="+")
    p.add_argument("-j",type=int,default=10)
    args=p.parse_args()
    for name in args.phase:
        execute(name,args.j)
