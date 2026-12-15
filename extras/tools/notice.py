"""Export a warning, a silent switch and an Earth race for the same biped.

The 20 s score and contact records still come from measure.trial. Playback
uses every tenth 2 ms state, including the exact stop on a fall.
"""
import argparse
import base64
from io import BytesIO
import json
import os
from pathlib import Path
import cv2 as cv
import numpy as np

from compare import verify
from geometry import axes
from measure import spec,trial
from practice import ROOT,save,sha
from running import shifted,EVENTS,worlds
from tools.timing import entrants,DELAYS
from track import layers

KEY=81001
DEST=ROOT/"player/worlds"
PREVIEW=dict(moon="noise/moonLow/768",ice="noise/iceWide/896",leg="balance/leg/512",mix="physics8/medley/128")
cv.setNumThreads(1)


def paint(out):
    cwd=Path.cwd()
    try:
        os.chdir(ROOT/"live")
        earth=layers(0)[2]
        for w in range(4):
            sky,rail,track=layers(w)
            page=np.zeros((920,1500,3),np.uint8)
            page[:137]=cv.resize(sky[100:,:1920],(1500,137),interpolation=cv.INTER_AREA)
            page[137:160]=cv.resize(rail[:,:1920],(1500,23),interpolation=cv.INTER_AREA)
            page[160:760]=cv.resize(track[:,:1920],(1500,600))
            page[560:760]=cv.resize(earth[:,:1920],(1500,600))[-200:]
            for y in (160,360,560,760):
                cv.line(page,(0,y),(1499,y),(245,250,255),3,cv.LINE_AA)
            assert cv.imwrite(str(out/(str(w)+".jpg")),page,[cv.IMWRITE_JPEG_QUALITY,94])
    finally:
        os.chdir(cwd)


def lane(source,event,offset,muted):
    file,cfg=spec("physics",("no-alert/" if muted else "")+source)
    assert cfg["alert"] and cfg.get("disabled_warning",False)==muted
    dest=BytesIO()
    plan=worlds(event,2500) if event=="earth" else shifted(event,2500,offset)
    opts=None if event=="earth" else dict(move_steps=offset)
    r,_=trial(file,cfg,KEY,event,record=dest,override=opts)
    dest.seek(0)
    with np.load(dest) as raw:
        q,v,u,ctrl,m=(raw[k] for k in ("qpos","qvel","actions","ctrl","metres"))
        np.testing.assert_array_equal(raw["plan"],plan)
    assert q.shape==v.shape==(len(u)*4+1,9) and len(m)==len(u)+1
    np.testing.assert_allclose(q[::4,0]-q[0,0],m,atol=1.e-12)
    assert r["metres"]==m[-1]
    # These entrants command six joints directly. On the weak-leg track
    # check the actual drive delivered to all six, before and after both changes.
    delivered=u.astype(float)
    if event=="leg":
        delivered[plan[1][0]:plan[-1][0],3:]*=.35
    np.testing.assert_array_equal(ctrl,delivered)
    # Never interpolate a fallen athlete through a later part of the race.
    ticks=np.minimum(np.arange(0,10001,10),len(q)-1)
    p,radii,parts,dt=axes("walk",np.concatenate((q[ticks],q[-1:])))
    assert len(parts)==7 and dt==.002 and len(p)==1002
    x=q[ticks,0]-q[0,0]
    p=p[:-1]
    p[...,0]-=x[:,None,None]
    assert abs(p).max()<3.0
    pts=base64.b64encode(np.rint(p*1000).astype("<i2").tobytes()).decode()
    y=(p[...,1].min(axis=2)-radii).min(axis=1)
    record=dict(event=event,muted=muted,source=source,sha256=sha(file),digest=r["digest"],
                last=len(q)-1,finish=r["finish"],metres=r["metres"],changes=int(r["changes"]),strict=int(r["goal"]),
                x=np.rint(x*1000).astype(int).tolist(),gap=np.rint(y*1000).astype(int).tolist(),poses=pts)
    if event!="earth":
        at=plan[-1][0]
        take=min(at+250,len(u))
        assert m[take]-m[min(at,len(u))]==r["post2"]
    return record,(q,v,u,ctrl)


def identical(a,b,through):
    # Positions and velocities up to and including the observation boundary,
    # actions strictly before it. Both could have stopped earlier.
    for i,(left,right) in enumerate(zip(a,b)):
        upto=through*4+1 if i<2 else through
        np.testing.assert_array_equal(left[:upto],right[:upto])


def event_tapes(event,source):
    earth,control=lane(source,"earth",0,False)
    snapshots=[]
    for offset in DELAYS:
        plan=shifted(event,2500,offset)
        onset=plan[1][0]
        warned,yes=lane(source,event,offset,False)
        silent,no=lane(source,event,offset,True)
        identical(yes,no,onset-250)
        identical(yes,control,onset-250)
        identical(no,control,onset)
        assert len({r["sha256"] for r in (warned,silent,earth)})==1
        early=min(len(yes[2]),len(no[2]),onset)
        where=np.flatnonzero(np.max(np.abs(yes[2][:early]-no[2][:early]),axis=1)>1.e-6)
        first=int(where[0]) if len(where) else None
        assert first is None or onset-250<=first<onset
        snapshots.append(dict(offset=offset,plan=plan,early=first,warned=warned,silent=silent))
    return dict(event=event,source=source,key=KEY,earth=earth,scenes=snapshots)


def main(a):
    if a.preview:
        chosen=PREVIEW
        out=a.preview.resolve()
    else:
        doc=verify()
        out=DEST
        chosen={ev:dict(entrants(ev,doc))["event"] for ev in EVENTS[1:]}
    if not a.check:
        out.mkdir(parents=True,exist_ok=False)
        paint(out)
    data={ev:event_tapes(ev,name) for ev,name in chosen.items()}
    text="window.NOTICE="+json.dumps(data,separators=(",",":"),allow_nan=False)+";\n"
    if not a.check:
        (out/"races.js").write_text(text)
        save(out/"audit.json",{p.name:sha(p) for p in sorted(out.glob("*"))})
    assert (out/"races.js").read_text()==text
    assert json.loads((out/"audit.json").read_text())=={
        f:sha(out/f) for f in ["races.js"]+[f"{i}.jpg" for i in range(4)]}
    for ev,item in data.items():
        times=[row["last"]/500 for row in (item["scenes"][1]["warned"],item["scenes"][1]["silent"],item["earth"])]
        print(ev,item["source"],times,flush=True)
    print(len(chosen)*(2*len(DELAYS)+1),"frozen races verified",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview",type=Path)
    parser.add_argument("--check",action="store_true")
    main(parser.parse_args())

