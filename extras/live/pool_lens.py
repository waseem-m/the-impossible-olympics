"""One matched training pair. Change only the scoring point on a frozen frame.

All displayed positions come from saved-policy MuJoCo reruns. Both swimmers
start with the same parameters and receive a different training reward.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
from io import BytesIO
import hashlib
import json

import cv2 as cv
import numpy as np

from art27 import AA, white, gold, navy, colors, point, slash, ink, black
from track import pool_background, layers, swimmer
from extra_meet import plain
from lens_extra import typefit as txt, marque, chip, COLD, MINT, CHARCOAL
from measure import spec, trial
from movies_extra import encode
from practice import ROOT, OUT, sha
from tools.discount import shape, geometry, record, jobs


KEY = 81001
SEED = 11011
OPEN, FREEZE, CHANGE, RELEASE = 150, 350, 515, 710
END = RELEASE + 950
GRAPH, TOTAL = END + 180, END + 545
STILLS = (24,258,403,564,737,1030,1322,1655,1772,1914,2144)
BASE = ("swim1/root","swim1/velocity")
BLUE = ink("62deff")
ORANGE = ink("ff9358")


def gather():
    # Both recordings are the first matched development pair, with
    # identical initial actor and critic weights and an identical test start.
    assert geometry() == 161
    a,b = (json.loads((OUT/source/"config.json").read_text()) for source in BASE)
    assert a["cfg"] == dict(b["cfg"], root=True)
    assert a["args"] == b["args"] and a["initial"] == b["initial"]
    assert b["args"]["gamma"] == .99 and a["cfg"]["seed"] == SEED
    selection = [j for j in jobs() if j[0] == SEED and j[1] == .99]
    checks = [record(j,KEY)[0] for j in selection]
    series, motion = [], []
    for lane,source in enumerate(BASE):
        seq = []
        assert json.loads((OUT/source/"done.json").read_text())["steps"] == 1310720
        for step in range(0,641,80):
            path,cfg = spec("pool",f"{source}/{step}")
            buf = BytesIO() if step==640 else None
            metrics, bars = trial(path,cfg,KEY,"pool",record=buf)
            assert not bars and metrics["seconds"]==20
            seq.append(dict(update=step,source=f"{source}/{step}",sha256=sha(path),
                            root=metrics["root"],body=metrics["metres"],digest=metrics["digest"]))
        assert metrics["digest"] == checks[lane]["digest"]
        series.append(seq)
        buf.seek(0)
        with np.load(buf) as raw:
            assert float(raw["dt"]) == .01 and raw["actions"].shape == (500,2)
            q = raw["qpos"]
            xy, centre = shape(q)
            np.testing.assert_allclose(centre[::4]-centre[0],raw["metres"],atol=1e-11)
            motion.append(np.concatenate((xy,q[:,None,:2],centre[:,None,:]),axis=1)-centre[0])
    motion = np.stack(motion)
    assert motion.shape == (2,2001,6,2)
    np.testing.assert_array_equal(motion[0,0],motion[1,0])
    assert series[0][0]["digest"]==series[1][0]["digest"]
    initial = motion[:,0,4:,0]
    scores = motion[:,100,4:,0]-initial
    assert scores[0,0]>scores[1,0] and scores[0,1]<scores[1,1]
    assert series[0][-1]["body"]<series[1][-1]["body"]
    for v,row in zip(scores,checks):
        np.testing.assert_allclose(v,[row["first_root"],row["first_body"]],atol=1e-11)
    assert series[0][-1]["root"]<series[1][-1]["root"]
    assert np.all(motion[1,1560:,4,0]>motion[0,1560:,4,0])
    meta=dict(key=KEY,seed=SEED,initial=a["initial"],discount=.99,decisions=1310720,dt=.01,
              points_sha256=hashlib.sha256(motion.astype("<f8").tobytes()).hexdigest(),
              first_s=scores.tolist(),history=series,frames=[tick(i) for i in range(TOTAL)])
    return motion, plain(meta)


def tick(frame):
    if frame<FREEZE:
        return max(0,(frame-OPEN)//2)
    return min(2000,100+2*max(0,frame-RELEASE))


def verify(archived):
    _, data = gather()
    assert data == archived
    seq=np.array(data["frames"])
    assert (seq[FREEZE:RELEASE]==100).all()
    assert np.array_equal(seq[OPEN:FREEZE],np.repeat(np.arange(100),2))
    assert np.array_equal(seq[RELEASE:END+1],np.arange(100,2001,2))
    return sum(len(s) for s in data["history"])


@lru_cache(1)
def background():
    sky, rail, _ = layers(0)
    im = np.full((1080,1920,3),navy,np.uint8)
    im[:157] = cv.resize(sky[109:,:1920],(1920,157),interpolation=cv.INTER_AREA)
    im[157:180] = cv.resize(rail[:,:1920],(1920,23),interpolation=cv.INTER_AREA)
    im[180:884] = cv.resize(pool_background(),(1920,704),interpolation=cv.INTER_CUBIC)
    for y in (180,532,884):
        cv.line(im,(0,y),(1919,y),ink("004d85"),17,AA)
        for i in range(0,1920,28):
            cv.line(im,(i,y),(i+14,y),gold if i%56 else ink("23a0cc"),10,AA)
            cv.line(im,(i,y-2),(i+13,y-2),white if i%56 else BLUE,2,AA)
    return im


def ring(im,p,active):
    r=17 if active else 12
    cv.circle(im,point(p),r,black,9,AA)
    cv.circle(im,point(p),r,white,5,AA)


def cross(im,p,active):
    for color,width in ((black,11),(gold,6)):
        cv.drawMarker(im,point(p),color,cv.MARKER_CROSS,41 if active else 28,width,AA)


def frame_card(im,head,narrative,accent=gold):
    im[900:] = navy
    slash(im,-32,928,61,112,accent,29)
    txt(im,head,69,951,46,accent,0,"BlackItalic",1780)
    txt(im,narrative,70,1021,34,white,0,"Bold",1796)


def graph(frame,meta):
    im=background().copy()
    marque(im,"SWIM SCHOOL")
    chip(im,"PPO     /     TRAINING PAIR   11011",955,37,486,COLD)
    chip(im,"START   81001",1466,37,394,white)
    cv.rectangle(im,(63,205),(1853,857),CHARCOAL,-1)
    txt(im,"One race after each checkpoint",120,264,46,white,face="BlackItalic")
    txt(im,"Whole-body distance in 20 seconds",120,326,31,COLD,face="Bold")
    for j,(col,title) in enumerate(((ORANGE,"Root reward"),(BLUE,"Body reward"))):
        x=1115+334*j
        cv.circle(im,(x,270),11,col,-1,AA)
        txt(im,title,x+26,270,32,col)
    def place(r):
        return (round(232+r["update"]*2.10),round(734-45*r["body"]))
    for i in range(0,9,2):
        y=734-45*i
        cv.line(im,(221,y),(1742,y),ink("294360"),2,AA)
        txt(im,str(i)+" m",195,y,26,COLD,1)
    for x in range(0,641,80):
        txt(im,str(x),round(232+x*2.10),777,25,COLD,.5)
    txt(im,"PPO updates",900,824,28,white,.5,"Bold")
    start = min(8,max(0,(frame-GRAPH)//17))
    for j,col in enumerate((ORANGE,BLUE)):
        rows=meta["history"][j][:start+1]
        points=np.array([place(r) for r in rows],np.int32)
        if len(rows)>1:
            cv.polylines(im,[points],False,col,6,AA)
        for spot in points:
            cv.circle(im,tuple(spot),11,navy,-1,AA)
            cv.circle(im,tuple(spot),8,col,-1,AA)
        if start:
            x,y=points[-1]
            txt(im,f'{rows[-1]["body"]:.2f} m',int(x)+30,int(y),31,col,face="BlackItalic")
    frame_card(im,"Same initial weights. Different strokes.",
       "Each swimmer trained for 1,310,720 decisions. The reward changed which point earned progress.")
    return im


def camera(t):
    # One uniform scale in each dimension for both lanes. Keep x=0 fixed.
    r=np.clip((t-2)/15,0,1)
    return 157-55*r*r*(3-2*r)


def paint(frame,poses,meta):
    if frame>=GRAPH:
        return graph(frame,meta)
    im=background().copy()
    k=tick(frame)
    t=k*.01
    scale=camera(t)
    anchor=615
    body=frame>=CHANGE
    stop=FREEZE<=frame<RELEASE
    subtitle="THE MOVING TARGET"
    marque(im,subtitle,length=733)
    slash(im,739,18,638,83,navy,32)
    ring(im,(795,59),not body)
    txt(im,"Root",829,59,34,white)
    cross(im,(1011,59),body)
    txt(im,"Centre of mass",1044,59,31,gold)
    slash(im,1400,18,545,84,navy,30)
    rate=("READY" if frame<OPEN else "¼ SPEED" if frame<FREEZE else "FREEZE" if stop
          else "REAL TIME" if frame<END else "FINISH")
    txt(im,rate,1454,59,26,MINT if stop else COLD)
    txt(im,f"{t:05.2f} s",1866,59,44,white,1,"BlackItalic")
    chip(im,"PRACTICE   /   81001     •     PAIR   11011",1441,115,500,white,size=21)
    for j in range(-1,10):
        x=round(anchor+j*scale)
        if x<316 or x>1509:
            continue
        for top in (189,541):
            if j:
                for start in range(top+3,top+329,25):
                    cv.line(im,(x,start),(x,start+8),ink("54b3cb"),2,AA)
            else:
                cv.line(im,(x,top),(x,top+334),white,3,AA)
        if j>=0:
            slash(im,x-40,511,80,42,navy,10)
            txt(im,str(j)+" m",x,532,21,gold if j==0 else white,.5)
    scores=(poses[:,k,4:,0]-poses[:,0,4:,0])[:,int(body)]
    best=int(np.argmax(scores))
    names=("ORANGE","BLUE")
    for j,col in enumerate((ORANGE,BLUE)):
        y=356+352*j
        a=poses[j,k]
        project=lambda data: data*[scale,-scale]+[anchor,y+18]
        v=project(a)
        assert np.min(v[:,0])>=310 and np.max(v[:,0])<1510 and min(v[:,1])>=y-149 and max(v[:,1])<=y+148
        # Trails mark the last half second of actual motion of the selected point.
        sample=project(poses[j,max(0,k-50):k+1,4+int(body)])
        for z in range(0,len(sample)-1,5):
            if np.linalg.norm(sample[z]-sample[-1])>25:
                cv.circle(im,point(sample[z]),2+z//9,white if not body else gold,-1,AA)
        path=np.stack((v[:3],v[1:4]),axis=1)
        # The white ring lies half a link behind the first joint. A dashed
        # construction line locates the empty point during the freeze.
        swimmer(im,path,colors[j],scale,v[5])
        if stop:
            for h in range(0,8,2):
                cv.line(im,point(v[1]+(v[4]-v[1])*h/8),point(v[1]+(v[4]-v[1])*(h+1)/8),white,3,AA)
        ring(im,v[4],not body)
        cross(im,v[5],body)
        if stop:
            u=v[4+int(body)]
            x0=anchor+poses[j,0,4+int(body),0]*scale
            for w,c in ((8,navy),(4,gold if body else white)):
                z=y+145
                cv.line(im,point([x0,z]),point([u[0],z]),c,w,AA)
                for x in (x0,u[0]):
                    cv.line(im,point([x,z-8]),point([x,z+8]),c,w,AA)
            for h in range(int(u[1])+22,z-13,14):
                cv.line(im,point([u[0],h]),point([u[0],h+6]),navy,5,AA)
                cv.line(im,point([u[0],h]),point([u[0],h+6]),gold if body else white,2,AA)
        slash(im,-55,y-83,346,166,col,39)
        slash(im,-55,y-83,337,166,navy,39)
        txt(im,names[j],31,y-27,39,col,face="BlackItalic")
        txt(im,("Root reward","Body reward")[j],31,y+32,28,white,face="Bold")
        slash(im,1546,y-110,434,220,navy,46)
        txt(im,"BODY TRAVEL" if body else "ROOT TRAVEL",1716,y-59,24,gold if body else COLD,.5)
        txt(im,f"{scores[j]:.3f} m",1717,y+5,51,white,.5,"BlackItalic")
        highlight=(stop or frame>=END) and best==j
        if highlight:
            chip(im,"AHEAD" if stop else "WINNER",1599,y+43,227,navy,gold,26)
        else:
            txt(im,("1 s split" if stop else "20 s race"),1716,y+65,24,COLD,.5,"Bold")
    if frame<OPEN:
        frame_card(im,"Who will lead after one second?",
           "Two swimmers started with the same weights. Orange learned to move the ring. Blue learned to move the cross.")
    elif frame<FREEZE:
        frame_card(im,"Watch the white ring.",
           "The ring sits behind the first hinge. When the swimmer bends, the ring can sit in open water.")
    elif frame<CHANGE:
        frame_card(im,"Orange leads by the ring.",
           "Look where the ring sits. Which swimmer has moved more of its body?",white)
    elif frame<RELEASE:
        frame_card(im,f"Same frame. Blue leads by {(scores[1]-scores[0])*100:.1f} cm.",
           "Only the scoring point changed. The gold cross tracks the mass of all three links.")
    elif t<5.8:
        frame_card(im,"Now let them swim.",
           "Both policies are frozen. The scoreboard follows the centre of mass. The tick marks are one metre apart.")
    elif t<10.8:
        frame_card(im,"Two joints. No paddles.",
           "Blue keeps bending and straightening its links. The simulated water resists motion across each link.")
    elif t<15.6:
        frame_card(im,"Why fold up?",
           "A quick turn sends the white ring forward. That earns Orange an early reward even if the swimmer hardly travels.")
    elif frame<END:
        roots=poses[:,k,4,0]-poses[:,0,4,0]
        frame_card(im,"And the white rings?",
           f"Blue’s ring has travelled {roots[1]:.2f} m. Orange’s ring has travelled {roots[0]:.2f} m. Blue leads by both measures.")
    else:
        frame_card(im,f"Blue wins by {scores[1]-scores[0]:.2f} m.",
           f"Orange moved its ring {meta['history'][0][-1]['root']:.2f} m. Its centre of mass travelled only {scores[0]:.2f} m.")
    return im


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview",action="store_true")
    args=parser.parse_args()
    poses,meta=gather()
    make=lambda frame:paint(frame,poses,meta)
    if args.preview:
        shots=[cv.resize(make(i),(576,324),interpolation=cv.INTER_AREA) for i in STILLS]
        shots.append(cv.resize(make(TOTAL-1),(576,324),interpolation=cv.INTER_AREA))
        image=np.vstack([np.hstack(shots[i:i+3]) for i in range(0,len(shots),3)])
        (ROOT/"logs").mkdir(exist_ok=True)
        assert cv.imwrite(str(ROOT/"logs/pool-preview.jpg"),image,[cv.IMWRITE_JPEG_QUALITY,95])
        cv.imwrite(str(ROOT/"logs/pool-freeze.jpg"),make(440))
        return
    beats=[(0,"intro"),(OPEN,"go"),(FREEZE,"tick"),(CHANGE,1),(RELEASE,0),(END,"end"),(GRAPH,"intro")]
    encode("pool-lens",TOTAL,make,beats,stills=STILLS,evidence=meta)


if __name__=="__main__":
    main()
