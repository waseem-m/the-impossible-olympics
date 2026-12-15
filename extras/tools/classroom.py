"""Reconstruct every first-bar approach in the extension, without a Python server."""
import argparse
import base64
import csv
import hashlib
import json
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path

import cv2 as cv
import numpy as np
from geometry import axes
from tools.posture import peak_pose
from measure import spec,export
from practice import sha,ROOT,OUT,save
from probe import CONDITIONS,take
from compare import DEST,KEYS,verify
from lens_extra import layers

ROLES=("race","teach")
BODIES=("cat","walk")
LOCATION=ROOT/"player"/"challenge"
EVIDENCE=OUT/"checks"/"classroom"
prefix="window.HEATS=window.HEATS||{};window.HEATS["
COLUMNS=("height_cm","reading_cm","collision","observed","pre","digest","decision",
         "jump","hit","clean","peak_gap","cross","peak_at","impact","landed",
         "passed","bar","duration","fell","stable","complete")
RATE=50
cv.setNumThreads(1)


def stadium(path):
    sky,rail,track=layers(0)
    im=np.zeros((864,1500,3),np.uint8)
    im[:147]=cv.resize(sky[100:,:1920],(1500,147),interpolation=cv.INTER_AREA)
    im[147:175]=cv.resize(rail[:,:1920],(1500,28))
    im[175:]=cv.resize(track[:,:1920],(1500,len(im)-175))
    for i,h in enumerate((374,604,834)):
        cv.line(im,(0,h+4),(1500,h+4),(151,197,233),2,cv.LINE_AA)
        cv.line(im,(0,h-199),(1500,h-199),(235,248,253),3,cv.LINE_AA)
        for x in range(-19,1540,127):
            cv.line(im,(x,h+27),(x+4,h+12),(217,232,250),3,cv.LINE_AA)
    cv.line(im,(0,862),(1500,862),(233,253,253),3,cv.LINE_AA)
    assert cv.imwrite(str(path),im,[cv.IMWRITE_JPEG_QUALITY,97])


def pack(task,entry,q):
    dt=.01 if task=="cat" else .002
    skip=5 if task=="cat" else 4
    stride=round(1./RATE/dt)
    assert stride*dt==1./RATE
    observed=bool(entry["observed"])
    cue=entry["decision"]*skip if observed else None
    # Every branch starts 0.20 s before the reveal. If an athlete falls
    # earlier all branches must display its real final two seconds instead.
    start=max(0,(cue-round(.20/dt)) if observed else (len(q)-1-round(2./dt)))
    end=min(len(q)-1,start+round(2.86/dt))
    ticks=np.arange(start,end+1,stride,dtype=int)
    # Force the first coordinate transform to use the real origin.
    p,radii,_,period=axes(task,q[np.r_[0,ticks]])
    assert period==dt
    p=p[1:]
    p[:,:,:,0]-=entry["bar"]
    gap=(p[...,1].min(axis=-1)-radii).min(axis=-1)
    # Signed fixed point coordinates, one extra column for the true gap.
    raw=np.column_stack((gap,p.reshape(len(p),-1)))
    if np.abs(raw).max()>=32.767:
        raise ValueError("Coordinate outside 16 bit display range")
    quantized=np.rint(1000*raw).astype("<i2")
    binary=quantized.tobytes()
    err=float(np.max(np.abs(quantized.astype(float)/1000-raw)))
    assert err<=.00050000001
    # Round event stamps UP to the next displayed tick. A recorded end
    # between samples remains at the last displayed pose.
    def frame(tick):
        return max(0,(tick-start+stride-1)//stride) if tick is not None and tick>=0 else -1
    confirmed=max(entry["passed"],entry["landed"]+round(.20/dt)) if entry["jump"] else -1
    clip=dict(n=len(p),pose=base64.b64encode(binary).decode("ascii"),
              read=entry["reading_cm"],height=entry["height_cm"] if entry["collision"] else 0,
              jump=entry["jump"],hit=entry["hit"],clear=entry["clean"],time=round(start*dt,4),
              cue=frame(cue),touch=frame(entry["impact"]),cross=frame(entry["cross"]),
              passed=frame(entry["passed"]),ok=frame(confirmed),top=frame(entry["peak_at"]),
              peak=entry["peak_gap"]*100.,fall=bool(entry["fell"] and end==len(q)-1),
              flight=entry["flight"])
    evidence=dict(start_tick=start,stop_tick=int(ticks[-1]),stride=stride,
                  end_tick=len(q)-1,samples=len(p),max_error_m=err,encoded=hashlib.sha256(binary).hexdigest())
    clip["photo"],shape=peak_pose(task,entry,q)
    evidence.update(shape)
    return clip,evidence


def sample(job):
    task,role,source,key=job
    file,cfg=spec(task,source)
    out={}
    evidence=[]
    for cond in CONDITIONS:
        r,u,h,q=take(file,cfg,key,cond,complete=True)
        clip,detail=pack(task,r,q)
        evidence.append(dict(task=task,label=role,source=source,key=key,branch=cond[0],
                             **{k:r[k] for k in COLUMNS},**detail))
        out[cond[0]]=clip
    assert len({r["pre"] for r in evidence})==1
    assert len({(r["cue"],r["time"]) for r in out.values()})==1
    return key,task+"-"+role,dict(bar=evidence[0]["bar"],source=source,clips=out),evidence


def lookup():
    verify()
    file=DEST/"cue1/branches.csv"
    assert sha(file)==json.loads((file.parent/"done.json").read_text())["raw"]
    with file.open() as f:
        expected={(r["task"],r["label"],r["key"],r["branch"]):r for r in csv.DictReader(f)
                  if r["label"] in ROLES}
    assert len(expected)==len(BODIES)*len(ROLES)*len(KEYS)*len(CONDITIONS)
    return expected


def check(expected,rows):
    assert len(rows)==len(expected)
    for row in rows:
        k=tuple(str(row[c]) for c in ("task","label","key","branch"))
        ref=expected[k]
        for name in ("source",*COLUMNS):
            value="" if row[name] is None else str(row[name])
            assert value==ref[name],(k,name,value,ref[name])
        assert float(row["max_error_m"])<=.00050000001
        assert int(row["stop_tick"])<=int(row["end_tick"])


def dump(dest,key,db):
    filename=dest/("start-"+str(key)+".js")
    obj=json.dumps(db,separators=(",",":"),allow_nan=False)
    filename.write_text(prefix+str(key)+"]="+obj+";\n")
    return filename


def launch(args):
    if args.practice:
        keys=[91001,91004,91008,91012]
        choices={"cat":{"race":"finish/repeat/128","teach":"flying/gauge/384"},
                 "walk":{"race":"clock/steady/384","teach":"flight/focus/512"}}
        if getattr(args,"tour",False):
            # Compact offline tour. Same 81001 demonstrators as the three-height films.
            keys=[81001,91001,92001,92002]
            choices["walk"]={"race":"cadence/nearCost/1152","teach":"order/walkshuffle1/384"}
        dest=args.practice
        record=dest/"evidence"
    else:
        expected=lookup()
        choices={t:{r:expected[t,r,str(KEYS[0]),"low"]["source"] for r in ROLES} for t in BODIES}
        keys=KEYS
        dest=LOCATION
        record=EVIDENCE
    groups=[(t,r,choices[t][r],k) for k in keys for t in BODIES for r in ROLES]
    dest.mkdir(parents=True,exist_ok=False)
    record.mkdir(parents=True,exist_ok=False)
    save(record/"plan.json",dict(groups=groups,practice=bool(args.practice)))
    stadium(dest/"stadium.jpg")
    meta=dict(practice=bool(args.practice),keys=keys,choices=choices,fps=RATE,
              source={t+"-"+r:sha(spec(t,choices[t][r])[0]) for t in BODIES for r in ROLES},counts={})
    all_rows=[]
    files={"stadium.jpg":sha(dest/"stadium.jpg")}
    with get_context("fork").Pool(args.j) as pool:
        current={}
        for key,role,data,entries in pool.imap(sample,groups,chunksize=1):
            if current:
                assert key==previous
            assert role not in current
            current[role]=data
            all_rows.extend(entries)
            previous=key
            held=meta["counts"].setdefault(role,{name:0 for name,_,_,off in CONDITIONS if not off})
            for branch in held:
                held[branch]+=int(data["clips"][branch]["jump"])
            if len(current)==4:
                path=dump(dest,key,current)
                files[path.name]=sha(path)
                current={}
                if key%10==0 or args.practice:
                    print("Reconstructed through start",key,flush=True)
    assert not current and len(all_rows)==len(groups)*len(CONDITIONS)
    export(record/"audit.csv",all_rows)
    if not args.practice:
        check(expected,all_rows)
    index=dest/"index.js"
    index.write_text("window.MATCHES="+json.dumps(meta,separators=(",",":"))+";\n")
    files[index.name]=sha(index)
    save(record/"done.json",dict(audit=sha(record/"audit.csv"),n=len(all_rows),files=files))
    print("Verified",len(all_rows),"approaches from",len(keys),"starts")


def validate():
    done=json.loads((EVIDENCE/"done.json").read_text())
    assert sha(EVIDENCE/"audit.csv")==done["audit"]
    for name,digest in done["files"].items():
        assert sha(LOCATION/name)==digest
    with (EVIDENCE/"audit.csv").open() as f:
        evidence=list(csv.DictReader(f))
    check(lookup(),evidence)
    assert done["n"]==len(evidence)
    print(len(evidence),"complete records and",len(done["files"]),"assets match")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("-j",type=int,default=4)
    p.add_argument("--practice",type=Path)
    p.add_argument("--check",action="store_true")
    p.add_argument("--tour",action="store_true",help="Use the teaching keys for the portable source edition.")
    opt=p.parse_args()
    if opt.tour and (opt.check or not opt.practice):
        p.error("Use --tour only with --practice DEST")
    validate() if opt.check else launch(opt)

