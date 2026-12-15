"""Change the height reading once on a stationary, solid 40 cm hurdle."""
from __future__ import annotations
import argparse
from collections import Counter
import csv
from hashlib import sha256
from io import BytesIO
import json
from math import sqrt
from multiprocessing import get_context
from pathlib import Path
from statistics import mean,stdev

import numpy as np

from compare import verify
from practice import ROOT,OUT,sha,save
from measure import export,spec
from probe import take
from tools.classroom import pack

STEPS=(360,300,240,180,120,60,0)
FILM=81001
KEYS=tuple(range(92801,92825))
EVIDENCE=OUT/"checks"/"late"
PLAYER=ROOT/"player"/"late"
PRACTICE={"cat":"flying/gauge/384","walk":"order/walkshuffle1/384"}
ARMS=((12,40),(40,12))


def fingerprint(q,v,a):
    return sha256(np.asarray(q).tobytes()+np.asarray(v).tobytes()+np.asarray(a).tobytes()).hexdigest()


class Change:
    """One change at the first qualifying control instant, including reversals."""
    def __init__(self,cm,after):
        self.cm=cm
        self.after=after
        self.at=-1
        self.actual=None
        self.prefix=None

    def __call__(self,e,bar,q,v,motors):
        if self.at>=0 or e.next!=0:
            return None
        gap=bar-e.x
        if -1.6<=gap<3.6 and gap<=self.cm/100:
            self.at=e.t
            self.actual=gap
            assert len(motors)==self.at
            assert len(q)==len(v)==e.t*e.skip+1
            self.prefix=fingerprint(q,v,motors)
            return self.after


def onset(a,b,hits,skip):
    # Conservatively omit the entire control period containing a contact.
    end=min([len(a),len(b)]+[i//skip for i in hits if i>=0])
    t=np.flatnonzero((np.abs(a[:end]-b[:end])>1e-6).any(axis=1))
    return int(t[0]) if len(t) else -1


def trial(job):
    task,source,key=job
    f,cfg=spec(task,source)
    skip,dt=(5,.01) if task=="cat" else (4,.002)
    controls={}
    clips={}
    rows=[]
    for a,b in ARMS:
        buf=BytesIO()
        row,m,h,q=take(f,cfg,key,("constant",40,a,False),archive=buf,complete=True)
        buf.seek(0)
        with np.load(buf) as z:
            v=z["v"]
        controls[a]=row,m,h,q,v
    assert len({r["pre"] for r,*_ in controls.values()})==1
    for a,b in ARMS:
        base,u,i,x,v=controls[a]
        for cm in (-1,*STEPS):
            change=Change(cm,b)
            if cm==-1:
                r,m,h,q=base,u,i,x
            else:
                tag="correct" if a==12 else "mislead"
                r,m,h,q=take(f,cfg,key,(tag,40,a,False),complete=True,amend=change)
            assert r["bar"]==base["bar"] and r["pre"]==base["pre"]
            assert r["collision"]==1 and r["height_cm"]==40 and r["decision"]==base["decision"]
            if cm==360:
                ref,motors,*_=controls[b]
                assert change.at==r["decision"] and ref["digest"]==r["digest"]
                assert np.array_equal(motors,m) and ref["jump"]==r["jump"]
            if change.at>=0:
                cut=change.at*skip
                assert change.at>=r["decision"]>=0
                assert change.prefix==fingerprint(x[:cut+1],v[:cut+1],u[:change.at])
                assert np.array_equal(m[:change.at],u[:change.at])
                assert np.array_equal(q[:cut+1],x[:cut+1])
                assert -1.6<=change.actual<=cm/100
                prefix=change.prefix
            else:
                assert np.array_equal(m,u) and r["digest"]==base["digest"]
                cut=-1
                prefix=fingerprint(x,v,u)
            first=onset(u,m,(i,h),skip)
            if first>=0:
                assert change.at>=0 and first>=change.at
            clip,detail=pack(task,r,q)
            stride=detail["stride"]
            shifted=-1 if cut<0 else (cut-detail["start_tick"]+stride-1)//stride
            before=int(cut>=0 and (h<0 or h>cut))
            record=dict(task=task,source=source,threshold_cm=cm,initial=a,
                        final=a if cm<0 else b,changed=int(cut>=0),
                        change_decision=change.at,change_tick=cut,display_frame=shifted,
                        change_s=cut*dt if cut>=0 else None,actual_m=change.actual,
                        before_hit=before,first_delta=first,changes_motor=int(first>=0),
                        base_jump=base["jump"],delta=r["jump"]-base["jump"],prefix=prefix,
                        command=sha256(m.tobytes()).hexdigest(),**r,**detail)
            clip.update(switchAt=shifted,after=record["final"],threshold=cm,
                        switchTime=record["change_s"],actual=record["actual_m"],
                        first=first*skip*dt if first>=0 else None,beforeHit=before)
            rows.append(record)
            clips[f"{a}_{cm}"]=clip
    return dict(task=task,key=key,source=source,bar=base["bar"],clips=clips),rows


def summary(rows,keys):
    out=[]
    for task in ("cat","walk"):
        for a,b in ARMS:
            for cm in (*STEPS,-1):
                g=[r for r in rows if int(r["key"]) in keys and r["task"]==task and
                   int(r["initial"])==a and int(r["threshold_cm"])==cm]
                assert sorted(int(r["key"]) for r in g)==list(keys)
                d=[int(r["delta"]) for r in g]
                add=lambda name:sum(int(r[name]) for r in g)
                counts=Counter(d)
                jumps=add("jump")
                assert jumps-add("base_jump")==sum(d)==counts[1]-counts[-1]
                out.append(dict(task=task,source=g[0]["source"],initial=a,final=a if cm<0 else b,
                                threshold_cm=cm,n=len(d),changed=add("changed"),
                                prior=add("changed")-add("before_hit"),response=add("changes_motor"),
                                jumps=jumps,contacts=add("hit"),gains=counts[1],lost=counts[-1],
                                ties=counts[0],difference=mean(d),se=stdev(d)/sqrt(len(d))))
    return out


def jobs(preview):
    if preview:
        return PRACTICE,(91001,91002)
    doc=verify()
    roster=doc["roster"]
    return {k:roster["runners"][v]["source"] for k,v in roster["lab"].items()},KEYS


def packed(var,data):
    return "window."+var+"="+json.dumps(data,allow_nan=False,separators=(",",":"))+";\n"


def run(out,dest,workers,preview):
    actors,keys=jobs(preview)
    todo=[(task,src,k) for task,src in actors.items() for k in (FILM,*keys)]
    plan=dict(actors=actors,keys=keys,film=FILM,levels=STEPS,
              checkpoints={src:sha(spec(task,src)[0]) for task,src in actors.items()})
    out.mkdir(parents=True,exist_ok=False)
    dest.mkdir(parents=True,exist_ok=False)
    save(out/"plan.json",plan)
    rows=[]
    with get_context("fork").Pool(workers) as pool:
        for record,values in pool.imap(trial,todo,chunksize=1):
            name=f"{record['task']}-{record['key']}.js"
            (dest/name).write_text(packed("CHANGE_TAPE",record))
            rows.extend(values)
    stats=summary(rows,keys)
    export(out/"starts.csv",rows)
    export(out/"summary.csv",stats)
    (dest/"index.js").write_text(packed("LATE",{**plan,"stats":stats}))
    save(out/"done.json",dict(rows=len(rows),summary=sha(out/"summary.csv"),raw=sha(out/"starts.csv"),
                              js={p.name:sha(p) for p in sorted(dest.glob("*.js"))}))


def check(out,dest,preview):
    actors,keys=jobs(preview)
    plan=json.loads((out/"plan.json").read_text())
    doc=json.loads((out/"done.json").read_text())
    assert plan["keys"]==list(keys) and plan["actors"]==actors
    assert plan["checkpoints"]=={src:sha(spec(task,src)[0]) for task,src in actors.items()}
    assert doc["summary"]==sha(out/"summary.csv") and doc["raw"]==sha(out/"starts.csv")
    assert doc["js"]=={p.name:sha(p) for p in sorted(dest.glob("*.js"))}
    data=list(csv.DictReader((out/"starts.csv").open()))
    assert len(data)==doc["rows"]==(len(keys)+1)*2*2*(len(STEPS)+1)
    stats=summary(data,keys)
    assert list(csv.DictReader((out/"summary.csv").open()))==[{k:str(v) for k,v in r.items()} for r in stats]
    assert (dest/"index.js").read_text()==packed("LATE",{**plan,"stats":stats})
    assert max(float(d["max_error_m"]) for d in data)<.000501
    print("Verified",len(data),"solid 40 cm trials,",len(keys),"comparison starts and one film key per body.")
    for task in actors:
        for a,_ in ARMS:
            print(task,a,"cm at first, jumps by switch threshold",
                  [(s["threshold_cm"],s["jumps"]) for s in stats if s["task"]==task and s["initial"]==a])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("-j",type=int,default=4)
    p.add_argument("--preview",action="store_true")
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    out=EVIDENCE.with_name("late_practice") if args.preview else EVIDENCE
    dest=PLAYER.parent/"practice"/"late" if args.preview else PLAYER
    if not args.check:
        run(out,dest,args.j,args.preview)
    check(out,dest,args.preview)

