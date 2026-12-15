"""Export real paired approaches at every centimetre. No browser physics engine."""
import argparse
import csv
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import cv2 as cv
import numpy as np
from geometry import axes,distance
from measure import spec,export
from practice import sha,OUT,ROOT,save
from probe import take
from lens_extra import layers
from extra_meet import plain

TARGET=ROOT/"player"/"lab"


def background(dest):
    sky,rail,track=layers(0)
    im=np.zeros((760,1500,3),np.uint8)
    im[:180]=cv.resize(sky[98:,:1920],(1500,180),interpolation=cv.INTER_AREA)
    im[180:220]=cv.resize(rail[:,:1920],(1500,40))
    im[220:]=cv.resize(track[:,:1920],(1500,540))
    for base in (456,726):
        cv.line(im,(0,base+3),(1500,base+3),(148,191,237),2,cv.LINE_AA)
        cv.line(im,(0,base-236),(1500,base-236),(250,254,255),4,cv.LINE_AA)
        for x in range(3,1500,122):
            cv.line(im,(x-9,base+27),(x+3,base+12),(251,251,255),3,cv.LINE_AA)
    assert cv.imwrite(str(dest),im,[cv.IMWRITE_JPEG_QUALITY,97])


def create(job):
    task,name,key,height,*distance_control=job
    first_x=distance_control[0] if distance_control else None
    h=int(height)
    file,cfg=spec(task,name)
    skip=5 if task=="cat" else 4
    dt=.01 if task=="cat" else .002
    step=round(.01/dt)
    records=[]
    actions=[]
    samples=[]
    for cond in (("true",h,h,False),("low",h,12,False)):
        r,u,hit,q=take(file,cfg,key,cond,complete=True,first_x=first_x)
        if not r["observed"]:
            raise ValueError("The policy fell before the first cue")
        cue=r["decision"]*skip
        start=cue-round(.12/dt)
        # Exactly 100 complete states per second. One cat step or five
        # biped integration steps. Relative positions are rounded to 1 mm.
        stop=min(len(q)-1, start+round(3.20/dt))
        ticks=np.arange(start,stop+1,step)
        # Use the actual unrounded coordinates for geometric verification.
        p,rad,body,period=axes(task,q[:stop+1])
        assert period==dt
        gap=(p[:,:,:,1].min(axis=-1)-rad).min(axis=-1)
        p[:,:,:,0]-=r["bar"]
        closest=distance(p,rad,0.,h/100)
        i,k=np.unravel_index(closest.argmin(),closest.shape)
        if r["jump"]:
            assert closest[i,k]>=-1e-8 and r["impact"]<0 and r["stable"]
        r.update(closest_tick=int(i),closest_body=body[k],closest_m=float(closest[i,k]),from_tick=start,to_tick=stop)
        records.append(dict(task=task,source=name,**r))
        actions.append(u)
        cut=lambda t:round((t-start)*dt*100) if t>=0 else -1
        samples.append(dict(start=round(start*dt,3),cue=cut(cue),impact=cut(r["impact"]),cross=cut(r["cross"]),
                            land=cut(r["landed"]),passed=cut(r["passed"]),jump=r["jump"],clean=r["clean"],
                            peak=round(100*r["peak_gap"],1),peakAt=cut(r["peak_at"]),flight=round(r["flight"],3),
                            hit=r["hit"],fellEarly=int(r["fell"] and len(q)<=stop+1),
                            z=np.round(gap[ticks]*1000).astype(int).tolist(),
                            poses=np.round(p[ticks].reshape(len(ticks),-1)*1000).astype(int).tolist()))
    assert records[0]["pre"]==records[1]["pre"]
    if h==12:
        assert records[0]["digest"]==records[1]["digest"] and samples[0]==samples[1]
    a,b=actions
    end=min([len(a),len(b)]+[r['impact']//skip for r in records if r['impact']>=0])
    diff=np.flatnonzero((np.abs(a[:end]-b[:end])>1.e-6).any(axis=1))
    response=None if not len(diff) else int(diff[0])
    if response is not None:
        assert response>=r["decision"]
    return records,dict(cm=h,response=response,lanes=samples)


def render(task,source,key,name,workers=2,*,first_x=None):
    folder=OUT/"examples"/name
    file,cfg=spec(task,source)
    plan=dict(task=task,source=source,sha256=sha(file),key=key,cm=list(range(10,43)),fixed=12,first_only=True)
    if first_x is not None:
        plan.update(first_x=first_x)
    folder.mkdir(parents=True,exist_ok=False)
    save(folder/"plan.json",plan)
    TARGET.mkdir(parents=True,exist_ok=True)
    script=TARGET/(name+".js")
    if script.exists():
        raise FileExistsError(script)
    if not (TARGET/"course.jpg").exists():
        background(TARGET/"course.jpg")
    raw=[]
    data=[]
    with get_context("fork").Pool(workers) as pool:
        jobs=[(task,source,key,h,first_x) for h in plan["cm"]]
        for rows,clips in pool.imap(create,jobs):
            raw.extend(rows)
            data.append(clips)
            if len(data)%8==0:
                print(name,len(data),flush=True)
    assert len({r["pre"] for r in raw})==1
    assert all(r["observed"] for r in raw)
    export(folder/"audit.csv",raw)
    info=dict(**plan,bar=raw[0]["bar"],clips=data)
    with script.open("x") as handle:
        handle.write("window.TRACKS=window.TRACKS||{};window.TRACKS["+json.dumps(name)+"]=")
        json.dump(plain(info),handle,separators=(",",":"),allow_nan=False)
        handle.write(";\n")
    save(folder/"done.json",dict(rows=len(raw),audit=sha(folder/"audit.csv"),data=sha(script)))
    print(script,script.stat().st_size,"bytes",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=("cat","walk"))
    p.add_argument("source")
    p.add_argument("key",type=int)
    p.add_argument("name")
    p.add_argument("-j",type=int,default=2)
    a=p.parse_args()
    assert a.key==81001 or 90000<=a.key<93000
    render(a.task,a.source,a.key,a.name,a.j)

