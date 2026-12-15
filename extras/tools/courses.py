"""Export complete 20-second hurdle races for browsing without an installed simulator."""
from __future__ import annotations
import argparse
import base64
import csv
from hashlib import sha256
import json
from io import BytesIO
from multiprocessing import get_context
from pathlib import Path
import cv2 as cv
import numpy as np

from compare import DEST,KEYS,verify,CHOICES
from geometry import axes
from measure import export,spec,trial
from practice import ROOT,OUT,save,sha
from track import layers

cv.setNumThreads(1)
ROLES=("race","teach")
LEVELS=("high","varied")
CUES={"":("",0),"Tall":("tall-gauge/",40),"LowCue":("low-gauge/",12),"Fixed":("fixed-gauge/",26)}
PRACTICE={
    "cat":{"race":"finish/repeat/128","teach":"flying/gauge/384"},
    "walk":{"race":"cadence/nearCost/1152","teach":"order/walkshuffle1/384"}
}
SET=(81001,92001,92002)
WEB=ROOT/"player"/"courses"
STATS=OUT/"checks"/"courses"


def serialize(data):
    return json.dumps(data,allow_nan=False,separators=(",",":"))


def art(dest):
    sky,rail,track=layers(0)
    assert cv.imwrite(str(dest/"crowd.jpg"),sky,[cv.IMWRITE_JPEG_QUALITY,96])
    assert cv.imwrite(str(dest/"rail.jpg"),rail,[cv.IMWRITE_JPEG_QUALITY,94])
    assert cv.imwrite(str(dest/"surface.jpg"),cv.resize(track,(2400,490),interpolation=cv.INTER_AREA),
                      [cv.IMWRITE_JPEG_QUALITY,94])


def pack(task,q,len_tick,score,bars,forced=0):
    skip=5 if task=="cat" else 4
    tick=.01 if task=="cat" else .002
    assert tick==len_tick
    step=round(.02/tick)
    last=len(q)-1
    assert 0<last<=1000*step and abs(score["seconds"]-last*tick)<1.e-6
    ids=np.minimum(np.arange(0,last+step,step),last)
    assert ids[-1]==last
    states=q[ids]
    p,radii,parts,dt=axes(task,states)
    assert dt==tick and len(parts)==(8 if task=="cat" else 7)
    # Absolute horizontal capsule coordinates in integer mm. Store one signed
    # 32-bit origin and signed 16-bit offsets from that rounded origin.
    x=q[:,0]-q[0,0]
    origin=np.rint(x[ids]*1000).astype("<i4")
    assert abs(score["metres"]-x[-1])<1.e-8
    gap=(p[...,1].min(axis=2)-radii).min(axis=1)
    values=np.column_stack((gap,p.reshape(len(ids),-1)))
    mm=np.rint(values*1000).astype(np.int64)
    err=float(np.max(np.abs(mm/1000-values)))
    assert err<=.0005000001
    mm[:,1::2]-=origin[:,None]
    assert np.max(np.abs(mm))<32767
    words=np.column_stack((origin.view("<i2").reshape(-1,2),mm.astype("<i2"))).astype("<i2")
    data=words.tobytes()
    def frame(i):
        return int((i+step-1)//step) if i>=0 else -1
    readings=[]
    markers=[]
    stop=-1
    for b in bars:
        active=x[:-1:skip]
        j=np.arange(len(active))*skip
        trigger=np.flatnonzero(((b["x"]-active)<3.6)&((b["x"]-active)>=-1.6)&(j>stop))
        cue=int(trigger[0]*skip) if len(trigger) else -1
        if b["passed"]>=0:
            assert cue>=0 and cue<b["passed"]
        readings.append(cue)
        stop=b["passed"] if b["passed"]>=0 else last
        flag=max(b["passed"],b["check"]) if b["jump"] else -1
        cm=round(100*b["height"])
        assert abs(cm/100-b["height"])<1.e-8
        markers.append(dict(x=b["x"],cm=cm,read=forced or cm,seen=frame(cue),
            cross=frame(b["cross"]),touch=frame(b["hit"]),off=frame(b["off"]),
            passed=frame(b["passed"]),land=frame(b["land"]),credit=frame(flag),
            jump=b["jump"],clean=b["clean"],flight=b["flight"],gap=b["gap"]))
    assert sum(b["jump"] for b in markers)==score["jumps"]
    return (dict(n=len(ids),duration=score["seconds"],finish=score["finish"],metres=score["metres"],
                 jumps=score["jumps"],constant=forced,marks=markers,digest=score["digest"],
                 motion=base64.b64encode(data).decode("ascii")),
            dict(sha=sha256(data).hexdigest(),max_error_m=err,frames=len(ids),last=last,
                 cue=readings[0],seconds=score["seconds"],digest=score["digest"]))


def build(job):
    task,roles,key,level,dest=job
    out={}
    audit=[]
    layout=None
    start=None
    for role in ROLES:
        prefix=None
        for tag,(mode,fixed) in CUES.items():
            label=role+tag
            source=mode+roles[role]
            path,cfg=spec(task,source)
            capture=BytesIO()
            score,bars=trial(path,cfg,key,task,level,record=capture)
            assert len(bars)==7
            course=[(b["x"],b["height"]) for b in bars]
            if layout is None:
                layout=course
            assert layout==course
            capture.seek(0)
            with np.load(capture) as z:
                q=z["qpos"]
                clip,detail=pack(task,q,float(z["dt"]),score,bars,fixed)
                stop=detail["cue"]
                skip=5 if task=="cat" else 4
                pre=q[:stop+1] if stop>=0 else q
                pv=z["qvel"][:len(pre)]
                pa=z["actions"][:stop//skip] if stop>=0 else z["actions"]
                h=sha256(pre.tobytes()+pv.tobytes()+pa.tobytes()).hexdigest()
                if prefix is None:
                    prefix=h
                assert prefix==h
                si=sha256(q[0].tobytes()+pv[0].tobytes()).hexdigest()
                if start is None:
                    start=si
                assert start==si
            out[label]=clip
            flat={f"{i}_{k}":v for i,b in enumerate(bars) for k,v in b.items()}
            audit.append(dict(task=task,level=level,source=source,key=key,label=label,
                         finish=score["finish"],metres=score["metres"],jumps=score["jumps"],
                         hits=score["hits"],prefix=prefix,start=si,**detail,**flat))
    name=f"{task}-{level}-{key}"
    content=dict(task=task,key=key,level=level,sources=roles,clips=out)
    script=dest/(name+".js")
    script.write_text('window.SEVEN=window.SEVEN||{};window.SEVEN["'+name+'"]='+serialize(content)+';\n')
    print("Packed",name,flush=True)
    return audit


def setup(preview):
    if preview:
        return PRACTICE,list(SET)
    verify()
    chosen=json.loads(CHOICES.read_text())
    return {task:{r:chosen[task][r] for r in ROLES} for task in PRACTICE},KEYS


def run(folder,dest,workers,preview):
    roles,keys=setup(preview)
    jobs=[(task,policy,key,level,dest) for task,policy in roles.items() for level in LEVELS for key in keys]
    folder.mkdir(parents=True,exist_ok=False)
    dest.mkdir(parents=True,exist_ok=False)
    plan=dict(keys=keys,athletes=roles,levels=LEVELS,practice=preview,
              weights={s:sha(spec(t,s)[0]) for t,roles in roles.items() for s in roles.values()})
    save(folder/"plan.json",plan)
    art(dest)
    with get_context("fork").Pool(workers) as pool:
        evidence=[row for block in pool.imap(build,jobs,chunksize=1) for row in block]
    export(folder/"records.csv",evidence)
    (dest/"index.js").write_text('window.COURSES='+serialize(plan)+';\n')
    save(folder/"done.json",dict(rows=len(evidence),records=sha(folder/"records.csv"),
         files={p.name:sha(p) for p in sorted(dest.iterdir())}))


def loaded(f):
    with f.open() as stream:
        yield from csv.DictReader(stream)


def check(folder,dest,preview):
    roles,keys=setup(preview)
    plan=json.loads((folder/"plan.json").read_text())
    doc=json.loads((folder/"done.json").read_text())
    assert plan["keys"]==keys and plan["athletes"]==roles and plan["practice"]==preview
    assert plan["weights"]=={s:sha(spec(t,s)[0]) for t,roles in roles.items() for s in roles.values()}
    assert doc["files"]=={p.name:sha(p) for p in dest.iterdir()}
    assert doc["records"]==sha(folder/"records.csv")
    records=list(loaded(folder/"records.csv"))
    assert len(records)==doc["rows"]==len(keys)*len(roles)*len(LEVELS)*len(ROLES)*len(CUES)
    assert max(float(r["max_error_m"]) for r in records)<.000501
    def key(r):
        return tuple(r[c] for c in ("task","level","key","label"))
    index={key(z):z for z in records}
    assert len(index)==len(records)
    expected={ (t,h,str(k),r+tag) for t in roles for h in LEVELS for k in keys for r in ROLES for tag in CUES}
    assert set(index)==expected
    for t in roles:
        cases=[r for r in records if r["task"]==t]
        assert all(len({r["start"] for r in cases if r["key"]==str(k)})==1 for k in keys)
        if not preview:
            count=nbars=0
            for r in loaded(DEST/t/"starts.csv"):
                if key(r) in index:
                    count+=1
                    check=index[key(r)]
                    for col in ("source","digest","metres","jumps","hits","seconds","finish"):
                        assert check[col]==r[col],(key(r),col)
            for r in loaded(DEST/t/"bars.csv"):
                if key(r) in index:
                    nbars+=1
                    check=index[key(r)]
                    for col in ("x","height","cross","hit","passed","clean","jump","off","land",
                                "check","stable","flight","gap","apex","force"):
                        assert check[str(int(r["bar"])-1)+"_"+col]==r[col],(key(r),col)
            assert count==len(cases) and nbars==count*7
    print("Verified",len(records),"courses and",len(records)*7,"hurdles.",
          sum(int(r["frames"]) for r in records),"poses at 50 Hz including endpoints.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("-j",type=int,default=5)
    p.add_argument("--check",action="store_true")
    p.add_argument("--preview",action="store_true")
    p.add_argument("--out",type=Path)
    p.add_argument("--web",type=Path)
    a=p.parse_args()
    out=a.out or (STATS.with_name("courses_preview") if a.preview else STATS)
    dest=a.web or (WEB.parent/"practice"/"courses" if a.preview else WEB)
    if not a.check:
        run(out,dest,a.j,a.preview)
    check(out,dest,a.preview)

