"""Counterfactual command assay. All red/green assignments keep the same 3 s clock."""
import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
from multiprocessing import get_context
from time import monotonic
import numpy as np

from actors import actor
from academy.analysis import save,estimate,mean
from academy.environment import Lesson,OUT,HOME
from academy.exam import trial,adjudicate
from academy.replay import diagnosis
from academy.train import sha
from academy.examine import ARMS,SEEDS

DAYS = (4,12,28,128)
KEYS = range(333102,333126)
FIELDS = ("both","red","green","left","red_fall","green_fall","movement","change")


@lru_cache(maxsize=1)
def track():
    return Lesson(record=True)


def run(path,key,green):
    course = track()
    obs = course.begin("stand",key)
    policy = actor(path)
    while not course.stop:
        if green:
            obs[18:20] = 0.
        action = policy(obs)
        if not course.t:
            first = action.copy()
            initial = obs.copy()
        course.advance(action)
        obs = course.obs()
    r,_ = adjudicate(course)
    q = course.trace[:r["stop"]+1].copy()
    return r,q,initial,first


def compare(path,key,*,verify=True):
    a,x,s,u = run(path,key,False)
    b,y,t,v = run(path,key,True)
    if verify:
        r,_,e = trial(path,"stand",key)
        assert r==a
        np.testing.assert_array_equal(x,e.trace[:a["stop"]+1])
    assert np.flatnonzero(s!=t).tolist()==[18] and s[18]==1. and t[18]==0.
    np.testing.assert_array_equal(x[0],y[0])
    green = int(b["fall"]<0 and y[-1,0]>=6.)
    why = diagnosis(a,x) or a["status"]
    red = a["success"]
    metrics = dict(both=red*green,red=red,green=green,left=int(why=="Left zone"),
                   red_fall=int(a["fall"]>=0),green_fall=int(b["fall"]>=0),
                   movement=float(y[-1,0]-x[-1,0]),change=float(abs(u-v).mean()),
                   red_end=a["stop"],green_end=b["stop"],red_x=a["metres"],green_x=b["metres"],
                   why=why)
    return metrics,x,y


def assay(job):
    path,seed,arm,u,keys = job
    data = []
    poses = hashlib.sha256()
    for k in keys:
        m,x,y = compare(path,k,verify=True)
        poses.update(x.tobytes())
        poses.update(y.tobytes())
        data.append(dict(arm=arm,seed=seed,unit=u,key=k,**m))
    return data,dict(arm=arm,seed=seed,unit=u,checkpoint=sha(path),poses=poses.hexdigest())


def summary(rows,seeds,ages,arms,keys):
    cells = defaultdict(list)
    for r in rows:
        cells[r["arm"],r["unit"],r["seed"]].append(r)
    assert len(cells)==len(arms)*len(seeds)*len(ages)
    table = []
    scores = {}
    for (a,u,s),records in cells.items():
        assert [r["key"] for r in records]==list(keys)
        assert all(r["both"]==r["red"]*r["green"] for r in records)
        metrics = {v:mean([r[v] for r in records]) for v in FIELDS}
        scores[a,u,s] = metrics
        table.append(dict(arm=a,unit=u,seed=s,**metrics))
    contrasts = []
    if len(seeds)>1:
        for a in arms:
            for u in ages:
                for field in FIELDS:
                    current = np.array([scores[a,u,s][field] for s in seeds])
                    ref = np.array([scores[a,12,s][field] for s in seeds])
                    contrasts.append(dict(arm=a,unit=u,metric=field,average=mean(current),
                        reference=mean(ref),**estimate(current-ref)))
    return table,contrasts


def collect(group,dest,slots,seeds,keys,workers):
    assert slots%128==0 and len(set(keys))==len(keys)
    jobs = []
    for s in seeds:
        for a in ARMS:
            p = OUT/group/f"{a}-{s}"
            assert (p/"complete.json").is_file()
            assert len(json.loads((p/"setup.json").read_text())["order"])==slots
            for u in DAYS:
                path = p/f"{u*slots//128}.pt"
                assert path.is_file()
                jobs.append((path,s,a,u,keys))
    dest.mkdir(exist_ok=False,parents=True)
    start = monotonic()
    rows,proof = [],[]
    with get_context("fork").Pool(workers) as pool:
        for i,(data,p) in enumerate(pool.imap(assay,jobs),1):
            rows.extend(data)
            proof.append(p)
            if i%28==0:
                print(len(rows),"pairs",round(monotonic()-start,1),"s",flush=True)
    table,contrasts = summary(rows,seeds,DAYS,ARMS,keys)
    save(dest/"starts.csv",rows)
    save(dest/"receipts.csv",proof)
    save(dest/"students.csv",table)
    if contrasts:
        save(dest/"effects.csv",contrasts)
    meta = dict(seeds=seeds,keys=list(keys),arms=ARMS,ages=DAYS,group=group,
                slots=slots,source=sha(HOME/"signals.py"),comparisons=len(rows),
                hashes={p.name:sha(p) for p in sorted(dest.glob("*.csv"))})
    (dest/"audit.json").write_text(json.dumps(meta,indent=2))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=10)
    p.add_argument("--trial",action="store_true")
    a = p.parse_args()
    if a.trial:
        collect("rate22",OUT/"signals-test",128,(3201,3202),range(321402,321408),a.workers)
    else:
        collect("confirm",OUT/"signals",384,SEEDS,KEYS,a.workers)
