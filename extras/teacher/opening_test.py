"""Verify the opening pilot, its advancement rule and sealed continuation. One career."""
from argparse import ArgumentParser
from functools import lru_cache
from itertools import product
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic,process_time

import numpy as np
import torch

from academy.analysis import save
from academy.train import sha
from teacher import (duel,finish as f,last_stride as last,opening as a,overtime as o,
                     relay as r,sprint_score as s,stride_scores as stride)

FINAL = s.PUBLIC/"open-exam"
TYPES = ("learn","copy","blend")
ALWAYS = ("early","half","early-688","copy-x2","weights-x2","motors-x2")
CANDIDATES = {f"{v}-{k}":(v,k) for v,k in product(TYPES,a.TICKS)}
NAMES = (*ALWAYS,"kick","blend-late",*CANDIDATES)
assert len(set(NAMES))==17


def promotion(data):
    """Settle all nine candidates together. Ties use deployment cost, then earlier transition."""
    early = data["kick"]
    reference = data["half"]
    scores = {}
    out = []
    for arm,(choice,tick) in CANDIDATES.items():
        candidate = data[arm]
        count = (candidate<6001).sum(axis=(0,2))
        diff = count-(reference<6001).sum(axis=(0,2))
        half = duel.head_to_head(candidate,reference)
        kick = duel.head_to_head(candidate,early)
        ok = min(diff)>=-1 and kick["legal"]>=kick["reference_legal"] and half["net"]>0.
        overall = kick["wins"]-kick["losses"]
        if ok:
            scores[arm] = (overall,kick["legal"],-TYPES.index(choice),-tick)
        out.append(dict(method=arm,race=int(count[0]),tour=int(count[1]),
                        vs_half=half["wins"]-half["losses"],vs_kick=overall,passes=kick["legal"],
                        eligible=int(ok)))
    win = max(scores,key=scores.get) if scores else None
    return [dict(z,promoted=int(z["method"]==win)) for z in out]


def promoted(folder=a.SELECTION):
    record = r.read(folder/"receipt.json")
    assert record["pilot"] and record["code"]==versions(True)
    assert record["files"]["choice.csv"]==sha(folder/"choice.csv")
    table = r.rows(folder/"choice.csv")
    assert [v["method"] for v in table]==list(CANDIDATES)
    names = [v["method"] for v in table if int(v["promoted"])]
    assert len(names)<=1
    return next(iter(names),None)


def menu(pilot,selected):
    if pilot:
        return NAMES,()
    if selected is None:
        return ALWAYS,("kick",)
    tick = CANDIDATES[selected][1]
    return (*ALWAYS,"blend-late"),("kick",*(f"{m}-{tick}" for m in TYPES))


def extrapolate(early,late):
    assert len(early)==len(late)==6
    return [w+2.*(v-w) for w,v in zip(early,late,strict=True)]


def mixed(early,late):
    return [(v+w)*.5 for w,v in zip(early[4:],late[4:],strict=True)]


@lru_cache(None)
def policies(pilot,selected):
    early = f.initial()
    late = [r.weights("late")[k] for k in r.KEYS]
    initial = {"weights-x2":extrapolate(early,late),
               "copy-x2":o.gain(o.transplant(),2.)[-2:],"copy":mixed(early,late)}
    if pilot:
        kicks = {-1:o.pilot()["gain-2"]}
        openings = a.restore(a.SCREEN,s.PUBLIC/"relay",True)
    else:
        assert stride.select()==2.
        kicks = {k:o.gain(v,2.) for k,v in last.restore(last.PUBLIC,s.PUBLIC/"hand").items()}
        openings = a.restore(a.PUPILS,a.SOURCE,False) if selected else {}
    for k,v in kicks.items():
        initial["kick",k] = v[-2:]
    for k,v in openings.items():
        initial["learn",k] = v
    return {name:dict(zip(r.KEYS,ws if len(ws)==6 else early[:4]+ws,strict=True))
            for name,ws in initial.items()}


def choose(x,name,rep,pool):
    """Use the actual, floored specialist timer. No layout, key or pose id."""
    if name in ALWAYS[:3]:
        return r.decision(name,x)
    t = float(x[17])
    if name=="blend-late":
        return r.decision("half" if t>f.LIMIT else "late",x)
    if name in CANDIDATES:
        kind,tick = CANDIDATES[name]
        if t>1.-(tick-.5)/1500.:
            if kind=="blend":
                return r.decision("half",x)
            return r.motor(pool["copy" if kind=="copy" else ("learn",rep)],x)
        name = "kick"
    if t>f.LIMIT:
        return r.decision("early",x)
    if name=="motors-x2":
        e = r.decision("early",x)
        return np.clip(e+2.*(r.decision("late",x)-e),-1.,1.)
    return r.motor(pool[("kick",rep) if name=="kick" else name],x)


def before(a0,b0,until):
    q,x,u = a0
    z,y,v = b0
    n = min(len(u),until)
    np.testing.assert_array_equal(q[:4*n+1],z[:4*n+1])
    np.testing.assert_array_equal(x[:n],y[:n])
    np.testing.assert_array_equal(u[:n],v[:n])
    return n


@lru_cache(None)
def original():
    table = r.rows(stride.SCREEN/"attempts.csv")
    return {(z["skill"],int(z["key"]),z["method"]):z for z in table}


def listing(pilot,selected):
    fixed,new = menu(pilot,selected)
    return [(m,"") for m in fixed]+[(m,j) for j in o.SETS for m in new]


def heat(job):
    pilot,selected,task,key = job
    time = process_time()
    pool = policies(pilot,selected)
    runs,by_open,rows = {},{},[]
    for name,rep in listing(pilot,selected):
        student = -1 if pilot else rep
        row,tape = r.race(key,task,lambda x:choose(x,name,student,pool),record=True)
        q,x,u = tape
        assert len(x)==len(u)==row["steps"] and r.digest(u)==row["actions"]
        count = 0
        if name in ("early","half"):
            runs[name] = tape
        elif name in CANDIDATES:
            kind,tick = CANDIDATES[name]
            if kind=="blend":
                count = before(runs["half"],tape,tick)
            else:
                # Compare all prefixes which use the same learned or copied first output.
                old,previous = by_open.setdefault((kind,rep),(tape,tick))
                count = before(old,tape,min(tick,previous))
                by_open[kind,rep] = tape,tick
        else:
            count = before(runs["half" if name=="blend-late" else "early"],tape,f.TICK)
        np.testing.assert_array_equal(q[0],runs["early"][0][0])
        if pilot and name in (*ALWAYS[:3],"kick"):
            ref = original()[task,key,"gain-2" if name=="kick" else name]
            for col in ("trace","actions","status","success","prefix","hit","fall","stop"):
                assert ref[col]==str(row[col]),(key,name,col)
        rows.append(dict(method=name,rep=rep,origin=stride.reset(key),**row,
                         matched=count,precontact=int(0<=row["hit"]<=f.TICK*4)))
    return rows,process_time()-time


def summarize(rows,pilot,selected,quick):
    keys = (r.TRAIN if pilot else a.NEW)
    if quick:
        keys = keys[:2]
    fixed,vary = menu(pilot,selected)
    expected = ((t,k,name,rep) for t in r.TASKS for k in keys for name,rep in listing(pilot,selected))
    for row,(t,k,m,j) in zip(rows,expected,strict=True):
        assert (row["skill"],int(row["key"]),row["method"],str(row["rep"]))==(t,k,m,str(j))
        assert row["origin"]==stride.reset(k)
        assert int(row["precontact"])==int(0<=int(row["hit"])<=f.TICK*4)
    cube = duel.times(rows,o.SETS,keys,fixed,vary)
    tables = duel.summary(rows,cube,o.SETS)
    for v in tables["summary"]:
        v["early_contacts"] = sum(int(z["precontact"]) for z in rows if z["method"]==v["method"]
                                  and v["course"] in (z["skill"],"pooled"))
    if pilot:
        tables["choice"] = promotion(cube)
    else:
        tests = [("kick","weights-x2","net")]
        if selected:
            tests.extend((selected,name,"net") for name in ("half","kick"))
        tables["primary"] = duel.primary(cube,tests,731693,100 if quick else 24000)
    return tables


def versions(pilot):
    common = dict(script=sha(Path(__file__)),training=a.code(),analysis=sha(Path(duel.__file__)),
                  original=sha(stride.SCREEN/"receipt.json"),stride=sha(last.PUBLIC/"receipt.json"))
    if pilot:
        common["fit"] = sha(a.SCREEN/"receipt.json")
    else:
        common["study"] = sha(a.SELECTION/"receipt.json")
        if promoted() is not None:
            common["fit"] = sha(a.PUPILS/"receipt.json")
    return common


def run(dest,pilot,workers,quick):
    start = monotonic()
    selected = None if pilot else promoted()
    keys = r.TRAIN if pilot else a.NEW
    jobs = [(pilot,selected,t,k) for t in r.TASKS for k in (keys[:2] if quick else keys)]
    rows,expense = [],0.
    dest.mkdir(parents=True,exist_ok=False)
    with get_context("fork").Pool(workers) as pool:
        for i,(group,secs) in enumerate(pool.imap(heat,jobs),1):
            rows.extend(group)
            expense += secs
            if i%4==0 or i==len(jobs):
                print(i,len(jobs),len(rows),round(monotonic()-start,2),flush=True)
    duel.zip_scores(dest,rows)
    for name,stats in summarize(rows,pilot,selected,quick).items():
        save(dest/(name+".csv"),stats)
    doc = dict(code=versions(pilot),pilot=pilot,selected=selected,quick=quick,n=len(rows),
               steps=sum(row["steps"] for row in rows),workers=workers,cpu=expense,
               elapsed=monotonic()-start,files={p.name:sha(p) for p in sorted(dest.iterdir())})
    (dest/"receipt.json").write_text(json.dumps(doc,indent=2)+"\n")


def verify(dest,pilot,quick):
    doc = r.read(dest/"receipt.json")
    assert (doc["pilot"],doc["quick"])==(pilot,quick) and doc["code"]==versions(pilot)
    assert all(sha(dest/k)==v for k,v in doc["files"].items())
    assert doc["selected"]==(None if pilot else promoted())
    rows = duel.unroll(dest)
    assert len(rows)==doc["n"] and sum(int(z["steps"]) for z in rows)==doc["steps"]
    for name,stats in summarize(rows,pilot,doc["selected"],quick).items():
        s.same(dest/(name+".csv"),stats)
    print("Verified",len(rows),"development races")
    print((dest/("choice.csv" if pilot else "primary.csv")).read_text())


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("stage",choices=("pilot","exam"))
    p.add_argument("--quick",action="store_true")
    p.add_argument("--run",type=Path)
    p.add_argument("--workers",type=int,default=2)
    args = p.parse_args()
    pilot = args.stage=="pilot"
    if args.run:
        run(args.run,pilot,args.workers,args.quick)
    verify(args.run or (a.SELECTION if pilot else FINAL),pilot,args.quick)
