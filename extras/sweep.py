"""Fine grid for the Height Test. The primary three-height study uses different starts."""
import argparse
from collections import defaultdict
import csv
from multiprocessing import get_context
import json
from math import sqrt
from pathlib import Path
from statistics import mean,stdev
import numpy as np
from measure import spec,export
from probe import take
from practice import ROOT,OUT,sha,save

SAMPLE=list(range(92501,92525))
HEIGHTS=list(range(10,43))
DEMO=OUT/"height_grid"


def case(job):
    role,task,name,key,levels=job
    file,cfg=spec(task,name)
    assert 12 in levels
    sample={}
    skip=5 if task=="cat" else 4
    for h in levels:
        for label,size,reading,off in (("true",h,h,False),("fixed",h,12,False),("marker",26,h,True)):
            r,u,t,q=take(file,cfg,key,(label,size,reading,off),complete=True)
            r.update(task=task,source=name,role=role,h=h)
            assert r["complete"]
            if off:
                assert r["jump"] is None and t<0
            sample[h,label]=(r,u)
    assert len({z[0]["pre"] for z in sample.values()})==1
    ref,v=sample[12,"fixed"]
    assert sample[12,"true"][0]["digest"]==ref["digest"]
    for h in levels:
        r,u=sample[h,"fixed"]
        ticks=[x for x in (r["impact"],ref["impact"]) if x>=0]
        n=min(len(u),len(v),min(ticks)//skip if ticks else len(v))
        np.testing.assert_array_equal(u[:n],v[:n])
        r["equal_motor_prefix"]=n
    return [d for d,_ in sample.values()]


def stats(raw,levels,keys):
    groups=defaultdict(dict)
    for r in raw:
        j=(r["task"],r["role"],int(r["key"]))
        k=(int(r["h"]),r["branch"])
        assert k not in groups[j]
        groups[j][k]=r
    for task,role in sorted({j[:2] for j in groups}):
        ordered=[groups[task,role,k] for k in keys]
        def vec(h,b,c):
            return [float(row[h,b][c]) for row in ordered]
        for h in levels:
            actual=vec(h,"true","jump")
            under=vec(h,"fixed","jump")
            x=[100*z for z in vec(h,"marker","peak_gap")]
            z12=vec(12,"marker","peak_gap")
            dx=[a-100*b for a,b in zip(x,z12)]
            du=[p-q for p,q in zip(actual,under)]
            def se(v):
                return stdev(v)/sqrt(len(v)) if len(v)>1 else None
            yield dict(task=task,role=role,source=ordered[0][h,"true"]["source"],h=h,n=len(keys),
                       jumps=int(sum(actual)),fixed=int(sum(under)),hits=int(sum(vec(h,"true","hit"))),
                       fixed_hits=int(sum(vec(h,"fixed","hit"))),marker_cm=mean(x),marker_se=se(x),
                       crossed=int(sum(vec(h,"marker","crossed"))),change_cm=mean(dx),change_se=se(dx),
                       gain=mean(du),gain_se=se(du),rescued=sum(v>0 for v in du),lost=sum(v<0 for v in du))


def run(entries,keys,levels,folder,workers,lock=None):
    assert len(set(keys))==len(keys)>0 and len(set(levels))==len(levels)>0
    assert all(10<=x<=42 for x in levels) and 12 in levels
    assert len({(a,b) for a,b,c in entries})==len(entries)>0
    folder.mkdir(parents=True,exist_ok=False)
    jobs=[(role,task,name,key,levels) for key in keys for role,task,name in entries]
    save(folder/"plan.json",dict(entries=entries,levels=levels,keys=keys,lock=lock,
         weights={name:sha(spec(task,name)[0]) for role,task,name in entries}))
    raw=[]
    with get_context("fork").Pool(min(workers,len(jobs))) as pool:
        for n,rr in enumerate(pool.imap(case,jobs,chunksize=1),1):
            raw.extend(rr)
            if n%4==0 or n==len(jobs):
                print(n,"/",len(jobs),"series",len(raw),"complete runs",flush=True)
    assert len(raw)==len(jobs)*len(levels)*3
    export(folder/"branches.csv",raw)
    export(folder/"summary.csv",list(stats(raw,levels,keys)))
    save(folder/"done.json",dict(simulations=len(raw),hashes={f.name:sha(f) for f in folder.iterdir()}))


def check(folder):
    from compare import verify,LOCK
    doc=verify()
    d=json.loads((folder/"plan.json").read_text())
    assert d["lock"]==sha(LOCK) and d["keys"]==SAMPLE and d["levels"]==HEIGHTS
    assert d["entries"]==cases(doc)
    finished=json.loads((folder/"done.json").read_text())
    assert {f.name:sha(f) for f in folder.iterdir() if f.name!="done.json"}==finished["hashes"]
    with (folder/"branches.csv").open() as f:
        raw=list(csv.DictReader(f))
    assert len(raw)==len(cases(doc))*len(SAMPLE)*len(HEIGHTS)*3==finished["simulations"]
    source=list(stats(raw,HEIGHTS,SAMPLE))
    with (folder/"summary.csv").open() as f:
        saved=list(csv.DictReader(f))
    assert saved==[{k:str(v) for k,v in row.items()} for row in source]
    print("Verified",len(source),"summaries and",len(raw),"height tests")
    return source


def cases(doc):
    return [e for e in doc["probes"]["cue1"] if e[0] in ("race","teach")]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("run","check","practice"))
    p.add_argument("-j",type=int,default=4)
    p.add_argument("--out",type=Path)
    opt=p.parse_args()
    if opt.action=="practice":
        run([["teach","cat","adaptive1/jump/1280"],["teach","walk","adapt/low/128"]],
            [90111,90112],[10,12,26,32,40,42],opt.out or OUT/"checks"/"grid",opt.j)
    elif opt.action=="check":
        check(opt.out or DEMO)
    else:
        from compare import verify,LOCK
        doc=verify()
        run(cases(doc),SAMPLE,HEIGHTS,opt.out or DEMO,opt.j,sha(LOCK))
        check(opt.out or DEMO)
