"""The same bad reading, two very different outcomes. Replay at actual solver ticks."""
from argparse import ArgumentParser
import hashlib
import csv
import json
import numpy as np
import cv2 as cv

from extra_meet import plain
from geometry import axes,distance
from lens_extra import (typefit as text,marque,chip,slash,point,AA,colors,white,ink,
                        COLD,navy,RED,MINT,gold,athlete,draw_bar,layers)
from measure import spec
from movies_extra import encode
from practice import ROOT,OUT,sha

KEY=81001
NAME="photo-review"
CASES=("slope1","order-check")
LABELS=("Slope","Shuffle")
DT=.002
WALL=742
S=112
OPTIC=282
PANEL=1220
FIELD=ink("0b2343")
GRID=ink("234363")


def lane(folder,mode):
    src=OUT/"examples"/folder
    plan=json.loads((src/"plan.json").read_text())
    assert plan["complete"] and not plan["fast"]
    with (src/"branches.csv").open() as f:
        r,=[a for a in csv.DictReader(f) if int(a["key"])==KEY and a["branch"]==mode]
    name=r["source"]
    weight=sha(spec("walk",name)[0])
    assert plan["weights"][name]==weight
    with np.load(src/f"walk-{KEY}-{mode}.npz") as data:
        q,v,u=(data[k] for k in ("q","v","cmd"))
        assert hashlib.sha256(q.tobytes()+v.tobytes()).hexdigest()==r["digest"]
        p,rad,names,dt=axes("walk",q)
        z=(p[...,1].min(axis=-1)-rad).min(axis=1)
        np.testing.assert_allclose(z,data["gap"],atol=1e-10)
        assert float(data["dt"])==dt==DT and r["height_cm"]=="40"
    bx=float(r["bar"])
    p[...,0]-=bx
    x=q[:,0]-q[0,0]-bx
    sep=distance(p,rad,0.,.40)
    k,j=np.unravel_index(sep.argmin(),sep.shape)
    cross=int(r["cross"])
    assert x[cross-1]<0<=x[cross]
    assert abs(float(r["crossing_gap"])-z[cross])<1e-10
    assert bool(int(r["hit"]))==bool(np.min(sep)<0)
    meta=plain(dict(branch=mode,source=name,key=KEY,bar=bx,digest=r["digest"],pre=r["pre"],
              weights=weight,hit=int(r["impact"]),passage=int(r["passed"]),cross=cross,
              land=int(r["landed"]),jump=int(r["jump"]),reading=int(r["reading_cm"]),
              gap_at_cross_cm=100*z[cross],foot_at_cross=int(np.argmin(p[cross,...,1].min(axis=-1)-rad)),
              nearest=names[j],near_tick=k,nearest_mm=1000*sep[k,j],final=len(q)-1))
    return dict(data=meta,p=p,x=x,z=z,sep=sep.min(axis=1),rad=rad,u=u,q=q)


def tapes():
    lanes=[[lane(f,mode) for f in CASES] for mode in ("under","high")]
    a,b=lanes[0]
    c,d=lanes[1]
    for i,j in [(a,c),(b,d)]:
        assert i["data"]["pre"]==j["data"]["pre"]
        assert i["data"]["reading"]==12 and j["data"]["reading"]==40
        assert j["data"]["jump"]==1
    for l in (b,c,d):
        np.testing.assert_array_equal(a["q"][0],l["q"][0])
        assert a["data"]["bar"]==l["data"]["bar"]
    x,y=a["data"],b["data"]
    assert x["hit"]>=0 and not x["jump"] and y["jump"]
    assert y["gap_at_cross_cm"]<40<x["gap_at_cross_cm"]
    return lanes


def schedule(lanes):
    a,b=[r["data"] for r in lanes[0]]
    touch=a["hit"]-a["cross"]
    closest=b["near_tick"]-b["cross"]
    assert touch==43 and closest==73
    frames=[]
    audio=[]
    stills=[]
    def stay(k,t,tag,count,tone="tick"):
        audio.append((len(frames),tone))
        stills.append(len(frames)+count//2)
        frames.extend([(k,t,tag)]*count)
    def move(k,a,b,step):
        frames.extend((k,t,"motion") for t in range(a,b,step))
    stay(0,-115,"question",120,"intro")
    move(0,-115,0,1)
    stay(0,0,"cross",176)
    move(0,0,touch,1)
    stay(0,touch,"touch",120,3)
    move(0,touch,closest,1)
    stay(0,closest,"closest",165)
    move(0,closest,318,2)
    stay(0,318,"ruling",118)
    stay(1,-115,"repeat",104,"go")
    move(1,-115,0,2)
    stay(1,0,"read",96)
    move(1,0,327,2)
    stay(1,327,"end",178,"end")
    for case,t,tag in frames:
        assert all(0<=l["data"]["cross"]+t<len(l["x"]) for l in lanes[case])
    return frames,audio,stills


def stadium():
    sky,rail,ground=layers(0)
    im=np.empty((1080,1920,3),np.uint8)
    im[:170]=cv.resize(sky[90:,:1920],(1920,170))
    im[170:210]=cv.resize(rail[:,:1920],(1920,40))
    im[210:821,:PANEL]=cv.resize(ground[:,:1360],(PANEL,611))
    im[210:821,PANEL:]=FIELD
    im[821:]=navy
    for y in (210,515,820):
        cv.line(im,(0,y),(1919,y),white,3,AA)
    for b in (478,783):
        cv.line(im,(0,b+4),(PANEL,b+4),(164,198,237),3,AA)
        for i in range(-7,5):
            x=WALL+i*S
            cv.line(im,(x-9,b+30),(x+5,b+14),white,3,AA)
        for i in range(-9,9):
            x=PANEL+350+round(.1*i*OPTIC)
            if PANEL<x<1920:
                cv.line(im,(x,b-253),(x,b+26),GRID,1)
        for i in range(-2,5):
            y=round(b-.1*i*OPTIC)-85
            cv.line(im,(PANEL,y),(1919,y),GRID,1)
        for i in range(17):
            x=WALL-176+i*22
            cv.line(im,(x,b-round(S*.4)),(x+11,b-round(S*.4)),gold,2,AA)
    cv.line(im,(PANEL,210),(PANEL,821),white,3,AA)
    return im


def lens(im,base,track,t,c,settled):
    # Clip all drawing to the separate lens before compositing. The camera
    # shows the exact local radii of the three pairs of limb capsules.
    cell=im[base-266:base+34,PANEL+2:]
    h=cell.shape[0]
    top=266-85
    p=track["p"][t]*[OPTIC,-OPTIC]+[348,top+.4*OPTIC]
    pos=track["data"]
    hit=0<=pos["hit"]<=t
    if settled:
        valid=bool(pos["jump"])
        assert valid and t>=pos["land"]+100 or hit
        caption="Verified jump" if valid else "Bar hit"
        line=(f'Nearest surface    /    {pos["nearest_mm"]:.1f} mm' if valid else
              f'First impact    /    {pos["hit"]*DT:.3f} s')
        text(im,caption,PANEL+350,base-154,54,MINT if valid else RED,.5,"BlackItalic")
        text(im,line,PANEL+350,base-77,31,white,.5,"Heavy")
        return
    inkbar=RED if hit else gold
    a=round(.055*OPTIC)
    cv.rectangle(cell,(348-a,top),(348+a,h),inkbar,-1)
    cv.line(cell,(348-a,top),(348+a,top),white,2,AA)
    for dx in range(0,700,16):
        cv.line(cell,(dx,top),(dx+7,top),inkbar,1,AA)
    for k in (4,5,6,1,2,3):
        x,y=map(point,p[k])
        r=round(track["rad"][k]*OPTIC)
        colour=c if k in (3,6) else ink("95aac8")
        cv.line(cell,x,y,colour,r*2,AA)
        for end in (x,y):
            cv.circle(cell,end,r,colour,-1,AA)
        if k in (3,6):
            cv.line(cell,x,y,navy,round(.7*r),AA)
            cv.circle(cell,x,round(.30*r),white,-1,AA)
    t0=track["data"]["near_tick"]
    if t==t0 and not hit:
        cv.circle(cell,(348,top-8),57,white,3,AA)
    chip(im,"FOOT CAMERA",PANEL+15,base-254,233,white,navy,21)
    if hit:
        tag,cc="CONTACT",RED
    elif track["data"]["passage"]<=t:
        tag,cc="PAST BAR",MINT
    elif track["sep"][t]<.18:
        tag,cc=f'{track["sep"][t]*1000:.1f} mm',gold
    else:
        tag,cc="40 cm",gold
    chip(im,tag,PANEL+492,base-254,184,cc,navy,22)


class Review:
    def __init__(self):
        self.lanes=tapes()
        self.ticks,self.tones,self.stills=schedule(self.lanes)
        self.bg=stadium()
        self.cache={}
        self.proof=plain(dict(key=KEY,dt=DT,ticks=self.ticks,
            recordings=[[l["data"] for l in lines] for lines in self.lanes]))

    def frame(self,i):
        case,offset,state=self.ticks[i]
        if state in self.cache:
            return self.cache[state]
        im=self.bg.copy()
        marque(im,"THE PHOTO REVIEW","THE IMPOSSIBLE OLYMPICS",704)
        chip(im,"READS 40 cm" if case else "READS 12 cm",739,26,343,white,navy,27)
        chip(im,"ACTUAL 40 cm",1091,26,346,gold,navy,27)
        factor="0.1×" if not case and offset<73 else "0.2×"
        speed=factor+" SPEED" if state=="motion" else "FREEZE"
        chip(im,speed,1452,26,428,white,navy,27)
        for j,l in enumerate(self.lanes[case]):
            data=l["data"]
            c=colors[j]
            tick=data["cross"]+offset
            base=478+j*305
            x=WALL+l["x"][tick]*S
            a=l["p"][tick]*[S,-S]+[WALL,base]
            hit=0<=data["hit"]<=tick
            yes=data["jump"] and tick>=max(data["land"]+100,data["passage"])
            athlete(im,"walk",a,c,S,base,x,tick*DT)
            draw_bar(im,WALL,base,.4,S,"hit" if hit else "clear" if yes else None)
            lens(im,base,l,tick,c,state in ("ruling","end"))
            slash(im,-50,base-222,428,193,navy,41)
            text(im,LABELS[j].upper(),30,base-180,38,c,face="BlackItalic")
            text(im,f"{tick*DT:.3f} s",32,base-128,30,white,face="BlackItalic")
            text(im,"FLOOR GAP",31,base-70,20,COLD)
            text(im,f'{max(l["z"][tick],0)*100:.1f} cm',166,base-70,29,gold,face="BlackItalic")
            if state in ("cross","read"):
                pc=tuple(point(a[0].mean(axis=0)))
                cv.circle(im,pc,32,gold,3,AA)
                for y in range(pc[1]+36,base-55,10):
                    cv.line(im,(pc[0],y),(pc[0],y+4),white,2,AA)
        messages={
            "question":("Both read 12 cm. Which biped clears 40 cm?",
                        "Two different policies on start 81001. We align the replays when each torso crosses the centre of the bar."),
            "cross":("Orange has more air under its feet. Enough?",
                     "The box is 40 cm tall. Look where each runner’s feet are relative to the bar."),
            "touch":("Slope hits the bar 86 ms later.",
                     "When the torso crossed, both feet were still behind the bar. Watch the trailing foot come down."),
            "closest":("Shuffle passes within 16.2 mm of the box.",
                       "Its lowest foot was still behind the hurdle at torso crossing. The feet rise and pass the bar at different times."),
            "ruling":("Only Shuffle makes a verified jump.",
                      "We check the whole body through passage and require an upright landing. Now give both the correct reading."),
            "repeat":("Same start. Both now see the real 40 cm.",
                      "Each runner repeats its own approach exactly up to the first height reading."),
            "read":("The new jumps look different.",
                    "This is the same instant relative to each torso crossing. Both controllers have changed their actions."),
            "end":("Both clear 40 cm with the right reading.",
                   "The larger change in height did not win an extra point on this start. The smaller adjustment did."),
            "motion":("Watch the collision shapes in the foot camera.",
                      "The dashed line marks the box top. Millimetres give the shortest separation from the entire body near the bar.")
        }
        head,detail=messages[state]
        chip(im,f"{2*offset:+d} ms" if offset else "0 ms",42,150,225,white,navy,22)
        chip(im,"FROM TORSO CROSSING",268,150,356,COLD,navy,21)
        chip(im,"DEV    /    81001",1598,150,280,white,navy,22)
        text(im,head,65,906,49,gold if not case else MINT,face="BlackItalic",width=1770)
        text(im,detail,67,993,32,white,face="Heavy",width=1780)
        if state!="motion":
            self.cache[state]=im
        return im

    def make(self,preview=False):
        if preview:
            frames=[cv.resize(self.frame(i),(672,378),interpolation=cv.INTER_AREA) for i in self.stills]
            grid=np.vstack([np.hstack(frames[j:j+2]) for j in range(0,len(frames),2)])
            assert cv.imwrite(str(ROOT/"logs/preview-photo.jpg"),grid,[cv.IMWRITE_JPEG_QUALITY,97])
            print(len(self.ticks),self.stills,flush=True)
        else:
            encode(NAME,len(self.ticks),self.frame,self.tones,stills=self.stills,evidence=self.proof)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--preview",action="store_true")
    Review().make(p.parse_args().preview)

