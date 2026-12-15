"""A complete checkpoint series from two prior runs. No new fitting."""
from argparse import ArgumentParser
from collections import defaultdict
from multiprocessing import get_context
from statistics import mean,stdev
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
from measure import spec,export
from practice import ROOT,OUT,save,sha
from probe import CONDITIONS,take

FAMILIES={"cat":"flying/gauge","walk":"flight/focus"}
KEYS=[*range(92201,92225),81001]
TRIALS=[c for c in CONDITIONS if c[0] in ("low","mid","high","under","mark12","mark26","mark40")]
DATA=OUT/"learning"


def inputs(quick=False):
    sources={}
    for task,stem in FAMILIES.items():
        cfg=json.loads((OUT/stem/"config.json").read_text())["cfg"]
        assert cfg["height_basis"]==cfg["height_reference"]==.4 and cfg["fixed_reference"]
        for i in range(0,129 if quick else cfg["rounds"]+1,cfg["interval"]):
            key=f"{stem}/{i}"
            sources[key]=dict(task=task,updates=i,decisions=i*cfg.get("size",2048),hash=sha(spec(task,key)[0]))
    return dict(sources=sources,keys=[90139,90140,81001] if quick else KEYS,branches=TRIALS,quick=quick)


def perform(job):
    target,name,meta,k=job
    task=meta["task"]
    file,cfg=spec(task,name)
    body=[]
    sig={}
    for cond in TRIALS:
        path=target/f'{task}-{meta["updates"]}-{cond[0]}.npz' if k==81001 else None
        r,_,_,q=take(file,cfg,k,cond,archive=path,complete=True)
        if path:
            sig[path.name]=sha(path)
        # One metre beyond the first marker is still upstream of the
        # second height cue, even at the smallest layout spacing (6 m).
        x=q[:,0]-q[0,0]-r["bar"]
        i=np.flatnonzero(x>1.)
        upto=(int(i[0])+1) if len(i) else len(x)
        local=hashlib.sha256(q[:upto].tobytes()).hexdigest()
        body.append(dict(task=task,source=name,updates=meta["updates"],decisions=meta["decisions"],
                         prefix_x=local,**r))
    return body,sig


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def analyse(data,plan):
    # Every saved checkpoint appears at every start. Never average the
    # familiar film key into the new set.
    groups=defaultdict(dict)
    protected=defaultdict(set)
    approach=defaultdict(set)
    for r in data:
        task=r["task"]
        k=int(r["key"])
        assert r["source"] in plan["sources"] and k in plan["keys"]
        u=int(r["updates"])
        g=groups[task,u,k]
        assert r["branch"] not in g and int(r["complete"])
        g[r["branch"]]=r
        approach[task,k].add(r["pre"])
        if r["branch"]=="mark40":
            protected[task,k].add(r["prefix_x"])
    assert all(len(v)==1 for v in [*protected.values(),*approach.values()])
    if len(groups)!=len(plan["sources"])*len(plan["keys"]):
        raise ValueError("Missing checkpoint or start")
    cases=[]
    for (task,u,k),g in groups.items():
        assert set(g)=={cond[0] for cond in TRIALS}
        markers=[g["mark"+str(h)] for h in (12,26,40)]
        if u==0:
            assert len({r["digest"] for r in markers})==1
            assert g["under"]["digest"]==g["high"]["digest"]
        a,b,c=[100.*float(r["peak_gap"]) for r in markers]
        crossed=int(all(int(r["crossed"]) for r in markers))
        grow=int(crossed and b-a>=1.-1.e-10 and c-b>=1.-1.e-10)
        lo,mid,hi,wrong=[int(g[t]["jump"]) for t in ("low","mid","high","under")]
        cases.append(dict(task=task,updates=u,source=g["high"]["source"],key=k,decisions=int(g["high"]["decisions"]),
                          a=a,b=b,c=c,increase=c-a,crossed=crossed,up=grow,
                          low=lo,mid=mid,high=hi,under=wrong,benefit=hi-wrong,
                          triple=lo*mid*hi,both=lo*mid*hi*grow))
    summaries=[]
    for source,m in plan["sources"].items():
        r=[c for c in cases if c["source"]==source and c["key"]!=81001]
        assert len(r)==len(plan["keys"])-1
        out=dict(source=source,**m,n=len(r))
        for k in ("a","b","c","increase"):
            out[k]=mean(c[k] for c in r)
        out["se"]=stdev(c["increase"] for c in r)/len(r)**.5
        for k in ("crossed","up","low","mid","high","under","benefit","triple","both"):
            out[k]=sum(c[k] for c in r)
        summaries.append(out)
    return cases,summaries


def audit(d):
    report=json.loads((d/"done.json").read_text())
    for k,v in report["files"].items():
        assert sha(d/k)==v,k
    plan=inputs(report["quick"])
    assert json.loads((d/"plan.json").read_text())==json.loads(json.dumps(plan))
    cases,lines=analyse(rows(d/"branches.csv"),plan)
    for file,data in (("paired.csv",cases),("summary.csv",lines)):
        assert rows(d/file)==[{k:str(v) for k,v in r.items()} for r in data]
    print(d,report["starts"],"starts",report["branches"],"physical and marker runs verified")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--quick",action="store_true")
    p.add_argument("-j",type=int,default=3)
    p.add_argument("--audit",action="store_true")
    a=p.parse_args()
    target=OUT/"checks"/"development" if a.quick else DATA
    if not a.audit:
        plan=inputs(a.quick)
        target.mkdir(parents=True,exist_ok=False)
        save(target/"plan.json",plan)
        jobs=[(target,name,m,k) for name,m in plan["sources"].items() for k in plan["keys"]]
        digest={}
        data=[]
        with get_context("fork").Pool(a.j) as pool:
            for i,(batch,sig) in enumerate(pool.imap(perform,jobs,chunksize=1)):
                data.extend(batch)
                digest.update(sig)
                if i%25==0:
                    print(i+1,"/",len(jobs),flush=True)
        export(target/"branches.csv",data)
        pairs,lines=analyse(data,plan)
        export(target/"paired.csv",pairs)
        export(target/"summary.csv",lines)
        for f in ("plan.json","branches.csv","paired.csv","summary.csv"):
            digest[f]=sha(target/f)
        save(target/"done.json",dict(starts=len(jobs),branches=len(data),files=digest,quick=a.quick))
    audit(target)

