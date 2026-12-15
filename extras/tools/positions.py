"""Change only physical run-up length, first height and the corresponding reading."""
from argparse import ArgumentParser
from collections import defaultdict
from multiprocessing import get_context
from statistics import mean
import hashlib
import json
import csv
import numpy as np
from practice import OUT,sha,save
from measure import spec,export
from running import course
from probe import take,CONDITIONS

POLICIES={"cat":("cat","flying/gauge/384"),"biped":("walk","flight/focus/512"),
          "seven":("walk","reserve/again/1792")}
CM=[c for c in CONDITIONS if c[0] in ("low","mid","high","under")]
XS=tuple(8+.5*i for i in range(9))
DEST=OUT/"checks"/"distance"


def sig(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def one(job):
    label,k=job
    task,name=POLICIES[label]
    file,c=spec(task,name)
    assert c.get("high") and not c.get("range_preview")
    step=5 if task=="cat" else 4
    normal=course(k,20,"varied")[0][0]
    ref=take(file,c,k,CM[2],complete=True)[0]
    raw=[]
    prefix=None
    for at in XS:
        xrows={}
        for cond in CM:
            r,u,hit,q=take(file,c,k,cond,complete=True,first_x=at)
            assert r["bar"]==at and r["complete"]
            if normal==at and r["branch"]=="high":
                assert ref==r
            if prefix is None:
                assert at==8.
                prefix=(len(q) if not r["observed"] else r["decision"]*step+1)
            xrows[r["branch"]]=(r,u,hit)
            raw.append(dict(label=label,task=task,source=name,prefix8=sig(q[:prefix]),
                            standard=normal,**r))
        assert len({r["pre"] for r,_,_ in xrows.values()})==1
        a,u,i=xrows["high"]
        b,v,j=xrows["under"]
        end=min([len(u),len(v)]+[x//step for x in (i,j) if x>=0])
        if a["observed"]:
            assert np.array_equal(u[:a["decision"]],v[:a["decision"]])
            assert a["decision"]==b["decision"]
        delta=int(np.any(np.abs(u[:end]-v[:end])>1.e-6))
        for r in raw[-4:]:
            r["response"]=delta
    assert len(set(r["prefix8"] for r in raw))==1
    return raw


def summary(rows,n):
    per=defaultdict(dict)
    for r in rows:
        sig=r["label"],int(r["key"]),float(r["bar"])
        assert r["branch"] not in per[sig]
        per[sig][r["branch"]]=r
    assert len(per)==len(POLICIES)*n*len(XS)
    for lab,(task,source) in POLICIES.items():
        for at in XS:
            cases=[g for (l,k,d),g in per.items() if l==lab and d==at]
            assert len(cases)==n
            assert all(len(g)==4 and len(set(v["pre"] for v in g.values()))==1 for g in cases)
            totals={b:sum(int(g[b]["jump"]) for g in cases) for b in ("low","mid","high","under")}
            dz=[int(g["high"]["jump"])-int(g["under"]["jump"]) for g in cases]
            yield dict(label=lab,source=source,task=task,x=at,n=n,**totals,
                help=dz.count(1),hurt=dz.count(-1),net=sum(dz),moves=sum(int(g["high"]["response"]) for g in cases),
                high_hits=sum(int(g["high"]["hit"]) for g in cases),
                true_all=sum(all(int(g[b]["jump"]) for b in ("low","mid","high")) for g in cases))


def audit(where):
    lock=json.loads((where/"done.json").read_text())
    assert all(sha(where/k)==v for k,v in lock["files"].items())
    plan=json.loads((where/"plan.json").read_text())
    for label,(task,name) in POLICIES.items():
        assert plan["weights"][label]==sha(spec(task,name)[0])
    def read(k):
        with (where/k).open() as f:
            return list(csv.DictReader(f))
    rows=read("branches.csv")
    assert len(rows)==lock["runs"]
    for a in POLICIES:
        for k in plan["keys"]:
            rr=[r for r in rows if r["label"]==a and int(r["key"])==k]
            assert len(rr)==36 and len({r["prefix8"] for r in rr})==1
    assert read("table.csv")==[{k:str(v) for k,v in r.items()} for r in summary(rows,len(plan["keys"]))]
    print("Verified",len(rows),"first hurdle placement tests")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("-j",type=int,default=3)
    p.add_argument("--audit",action="store_true")
    p.add_argument("--quick",action="store_true")
    a=p.parse_args()
    d=DEST.with_name(DEST.name+"-test") if a.quick else DEST
    if not a.audit:
        d.mkdir(parents=True,exist_ok=False)
        keys=[90106] if a.quick else list(range(92151,92175))
        jobs=[(s,k) for s in POLICIES for k in keys]
        save(d/"plan.json",dict(keys=keys,sources=POLICIES,
            weights={l:sha(spec(*s)[0]) for l,s in POLICIES.items()},x=XS,conditions=CM))
        with get_context("fork").Pool(a.j) as pool:
            result=[]
            for i,rr in enumerate(pool.imap(one,jobs,chunksize=1)):
                result.extend(rr)
                print(i+1,"/",len(jobs),flush=True)
        export(d/"branches.csv",result)
        export(d/"table.csv",list(summary(result,len(keys))))
        save(d/"done.json",dict(runs=len(result),files={f:sha(d/f) for f in ("branches.csv","table.csv","plan.json")}))
    audit(d)

