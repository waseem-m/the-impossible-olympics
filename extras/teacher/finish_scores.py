"""Independent native grading, pairwise contrasts and locked Stage E advancement rule."""
from argparse import ArgumentParser
from functools import lru_cache
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic,process_time

import numpy as np

from academy.analysis import save
from academy.train import sha
from teacher import finish as f,relay as r,sprint_score as screen

TEST = range(434004,434028)
CONTROLS = ("early","late","half","early-688","early-250","late-250")
NAMES = CONTROLS+f.METHODS


@lru_cache(None)
def weights(folder,quick):
    return f.recover(folder,quick)


def perform(students,method,task,key):
    e = r.Lesson(record=True,version=2)
    e.begin(task,key)
    runner = r.visitors.sensor(e,r.card()["cfg"],12)
    x,u = [],[]
    while not e.stop:
        obs = runner.obs()
        assert obs[17]==np.float32(max(.5,1.-e.t/1500.))
        control = f.act(students[method],obs) if method in students else r.decision(method,obs)
        assert control.shape==(6,) and control.dtype==np.float32 and np.max(abs(control))<=1.
        x.append(obs)
        u.append(control)
        r.visitors.move(e,runner,control)
    res,bars = r.adjudicate(e)
    q = e.trace[:res["stop"]+1].copy()
    assert np.isfinite(q).all() and e.t==len(u)
    native = r.rebuild(e,q)
    assert [(b["jump"],b["hit"]>=0) for b in bars]==[(b["jump"],b["hit"]>=0) for b in native]
    safety,margin = r.safety(e,q,bars) if res["success"] else ("","")
    failure = next((b for b in bars if not b["jump"]),None)
    if failure is None:
        reason = res["status"]
    elif failure["hit"]>=0:
        reason = "contact"
    elif not failure["clean"]:
        reason = "no_passage"
    elif failure["flight"]<.08:
        reason = "flight"
    elif not failure["stable"]:
        reason = "landing"
    else:
        reason = "no_takeoff"
    row = dict(method=method,**res,steps=e.t,sweep=safety,mm=margin,trace=r.digest(q),
               actions=r.digest(np.asarray(u)),first_fault=reason)
    return row,(q,np.asarray(x),np.asarray(u))


def heat(students,names,task,key):
    base = {}
    rows = []
    for m in names:
        row,(q,x,u) = perform(students,m,task,key)
        if m in r.NAMES:
            base[m] = q,x,u
        np.testing.assert_array_equal(q[0],base["early"][0][0])
        count = 0
        if m in r.CUES or m in f.ROUTED:
            name,tick = r.CUES.get(m,("early",f.TICK))
            q0,x0,u0 = base[name]
            count = min(tick,len(u0))
            for left,right in ((q[:4*count+1],q0[:4*count+1]),(x[:count],x0[:count]),(u[:count],u0[:count])):
                np.testing.assert_array_equal(left,right)
        rows.append(dict(**row,matching=count))
    return rows


def one(job):
    folder,quick,t,k = job
    start = process_time()
    return heat(weights(folder,quick),NAMES,t,k),process_time()-start


def contrasts(rows,names):
    """Negative elapsed delta favours method. Separate legal ties and two failures."""
    paired = []
    for task in r.TASKS:
        values = {}
        for method in names:
            block = [v for v in rows if (v["method"],v["skill"])==(method,task)]
            key = [int(v["key"]) for v in block]
            assert key==sorted(set(key)) and len(block)>0
            if values:
                assert keys==key
            else:
                keys = key
            values[method] = np.array([r.rank(v) for v in block])
        for m,x in values.items():
            for ref,y in values.items():
                both = (x<6001)&(y<6001)
                delta = (x-y)[both]*2
                paired.append(dict(task=task,method=m,reference=ref,n=len(x),legal=int((x<6001).sum()),
                                   reference_legal=int((y<6001).sum()),wins=int((x<y).sum()),losses=int((x>y).sum()),
                                   ties=int((delta==0).sum()),both_failed=int(((x==6001)&(y==6001)).sum()),
                                   both_legal=len(delta),faster=int((delta<0).sum()),slower=int((delta>0).sum()),
                                   avg_ms=np.mean(delta) if len(delta) else None,
                                   median_ms=np.median(delta) if len(delta) else None))
    return paired


def shortlist(pairs):
    candidates = []
    for group,models in (("full",f.FULL),("head",f.ROUTED)):
        ranked = []
        for m in models:
            pair = [p for p in pairs if p["method"]==m and p["reference"]=="early"]
            assert len(pair)==2
            net = sum(p["wins"]-p["losses"] for p in pair)
            legal = sum(p["legal"] for p in pair)
            gains = [p["legal"]-p["reference_legal"] for p in pair]
            ok = (net>0 and min(gains)>=-1) or (sum(gains)>=3 and net>=0)
            ranked.append(dict(group=group,method=m,net=net,passes=legal,
                               race=gains[0],tour=gains[1],eligible=int(ok)))
        best = max((v for v in ranked if v["eligible"]),key=lambda v:(v["net"],v["passes"]),default=None)
        candidates.extend(dict(**v,advance=int(v is best)) for v in ranked)
    return candidates


def tables(rows,names=NAMES):
    pairs = contrasts(rows,names)
    overview = r.summarize(rows,names,oracle=False)
    for row in overview:
        block = [v for v in rows if (v["method"],v["skill"])==(row["method"],row["task"])]
        for status in ("contact","landing","no_passage","no_takeoff","flight","fall","timeout","invalid","pass"):
            row[f"first_{status}"] = sum(v["first_fault"]==status for v in block)
        assert sum(v for k,v in row.items() if k.startswith("first_"))==len(block)
    return {"summary":overview,"comparisons":pairs}


def grade(folder,dest,quick,workers):
    dest.mkdir(parents=True,exist_ok=False)
    start = monotonic()
    weights(folder,quick)
    jobs = [(folder,quick,t,k) for t in r.TASKS for k in (TEST[:1] if quick else TEST)]
    rows,cpu = [],0.
    with get_context("fork").Pool(workers) as pool:
        for i,(batch,use) in enumerate(pool.imap(one,jobs),1):
            cpu += use
            rows.extend(batch)
            if i%4==0 or i==len(jobs):
                print(i,len(jobs),round(monotonic()-start,1),flush=True)
    save(dest/"exam.csv",rows)
    base = tables(rows)
    for filename,table in base.items():
        save(dest/f"{filename}.csv",table)
    save(dest/"candidates.csv",shortlist(base["comparisons"]))
    proof = dict(n=len(rows),steps=sum(v["steps"] for v in rows),cpu=cpu,seconds=monotonic()-start,
                 source=sha(Path(__file__)),parent=sha(folder/"receipt.json"),quick=quick,
                 engine=sha(Path(r.__file__)),files={p.name:sha(p) for p in sorted(dest.iterdir())})
    (dest/"receipt.json").write_text(json.dumps(proof,indent=2)+"\n")


def audit(folder,dest,quick):
    weights(folder,quick)
    proof = r.read(dest/"receipt.json")
    assert proof["parent"]==sha(folder/"receipt.json") and proof["quick"]==quick
    assert proof["source"]==sha(Path(__file__)) and proof["engine"]==sha(Path(r.__file__))
    assert all(sha(dest/name)==stamp for name,stamp in proof["files"].items())
    records = r.rows(dest/"exam.csv")
    roster = [(t,k,m) for t in r.TASKS for k in (TEST[:1] if quick else TEST) for m in NAMES]
    assert len(records)==len(roster)==proof["n"]
    assert proof["steps"]==sum(int(v["steps"]) for v in records)
    for v,label in zip(records,roster,strict=True):
        assert (v["skill"],int(v["key"]),v["method"])==label
        assert int(v["success"])==bool(v["finish"])==(v["first_fault"]=="pass")==bool(v["sweep"])
        first,label_tick = r.CUES.get(label[2],("early",f.TICK if label[2] in f.ROUTED else 0))
        assert int(v["matching"])==min(label_tick,int(v["steps"]))
    base = tables(records)
    base["candidates"] = shortlist(base["comparisons"])
    for name,table in base.items():
        screen.same(dest/f"{name}.csv",table)
    print("Verified",len(records),"grades and",len(base["comparisons"]),"contrasts")


if __name__=="__main__":
    a = ArgumentParser()
    a.add_argument("folder",type=Path)
    a.add_argument("dest",type=Path)
    a.add_argument("--grade",action="store_true")
    a.add_argument("--workers",type=int,default=2)
    a.add_argument("--quick",action="store_true")
    args = a.parse_args()
    if args.grade:
        grade(args.folder,args.dest,args.quick,args.workers)
    audit(args.folder,args.dest,args.quick)
