"""A one-centimetre margin. Three genuine races on the same filmed approach."""
import argparse
import csv
from hashlib import sha256
import json

import cv2 as cv
import numpy as np

from extra_meet import plain
from geometry import axes, distance
from lens_extra import (typefit as text, marque, chip, slash, point, AA, colors,
                        white, ink, COLD, navy, RED, MINT, gold, athlete, draw_bar, layers)
from measure import spec
from movies_extra import encode
from practice import ROOT, OUT, sha
from probe import take

SOURCE="order/walkshuffle1/384"
KEY=81001
DT=.002
NAME="one-centimetre"
CASES=((41,12),(42,12),(42,42))
WALL,S,PANEL=731,110,1210
BG,GRID=ink("0a2243"),ink("1c3b5b")


def lane(cm, reading):
    path,cfg=spec("walk",SOURCE)
    cond=("low" if reading==12 else "true",cm,reading,False)
    row,cmd,hit,q=take(path,cfg,KEY,cond,complete=True)
    base=OUT/"examples/walk-shuffled-81001"
    with (base/"audit.csv").open() as f:
        old,=[r for r in csv.DictReader(f) if r["height_cm"]==str(cm) and r["reading_cm"]==str(reading)]
    assert old["digest"]==row["digest"]
    p,r,names,dt=axes("walk",q)
    assert dt==DT
    p[...,0]-=row["bar"]
    z=(p[...,1].min(axis=-1)-r).min(axis=1)
    x=q[:,0]-q[0,0]-row["bar"]
    clearance=distance(p,r,0,cm/100)
    at,body=np.unravel_index(clearance.argmin(),clearance.shape)
    overlaps=np.flatnonzero(clearance.min(axis=1)<0)
    # The RK4 contact is stamped with the start of the integration step.
    # A sampled position at the next tick can be the first visible overlap.
    assert dt==.002 and (hit<0)==(len(overlaps)==0)
    if hit>=0:
        assert overlaps[0]==hit+1
        assert clearance[hit].min()>0
    identity=plain(dict(sample=row,nearest=names[body],closest_tick=at,
                        nearest_mm=1000*clearance[at,body],commands=sha256(cmd.tobytes()).hexdigest()))
    return dict(q=q,u=cmd,z=z,x=x,p=p,r=r,info=identity,s=row,clearance=clearance.min(axis=1))


def races():
    a,b,c=[lane(*test) for test in CASES]
    assert len({r["s"]["pre"] for r in (a,b,c)})==1
    assert [r["s"]["jump"] for r in (a,b,c)]==[1,0,1]
    assert all(r["s"]["fell"] for r in (a,b,c))
    touch=b["s"]["impact"]
    assert touch==2344 and a["info"]["closest_tick"]==2347
    assert [round(l["clearance"][touch]*1000,1) for l in (a,b)]==[10.7,.7]
    assert a["s"]["cross"]==b["s"]["cross"]==2275
    assert round(a["info"]["nearest_mm"],1)==6.7 and a["info"]["nearest"]=="foot_geom"
    np.testing.assert_array_equal(a["q"][:touch+1],b["q"][:touch+1])
    np.testing.assert_array_equal(a["u"][:touch//4+1],b["u"][:touch//4+1])
    assert not np.array_equal(a["q"][touch+1],b["q"][touch+1])
    k=b["s"]["decision"]
    np.testing.assert_array_equal(b["u"][:k],c["u"][:k])
    assert np.max(abs(b["u"][k]-c["u"][k]))>1e-6
    return a,b,c


def timeline():
    frames,beats,stills=[],[],[]
    def pause(round_,t,label,n,sound=None):
        stills.append(len(frames))
        if sound is not None:
            beats.append((len(frames),sound))
        frames.extend([(round_,t,label,0)]*n)
    def motion(round_,a,b,step):
        frames.extend((round_,t,"motion",step) for t in range(a,b,step))
    pause(0,2095,"ask",125,"intro")
    motion(0,2095,2275,2)
    pause(0,2275,"crossing",112)
    motion(0,2275,2344,1)
    pause(0,2344,"last",125)
    motion(0,2344,2345,1)
    pause(0,2345,"impact",125,3)
    motion(0,2345,2347,1)
    pause(0,2347,"closest",132)
    motion(0,2347,2503,2)
    pause(0,2503,"results",93)
    pause(1,2096,"change",120,"go")
    motion(1,2096,2346,2)
    pause(1,2346,"response",113)
    motion(1,2346,2634,2)
    pause(1,2634,"verdict",193,"end")
    return frames,beats,stills


def background():
    sky,rail,ground=layers(0)
    im=np.full((1080,1920,3),navy,np.uint8)
    im[:170]=cv.resize(sky[90:,:1920],(1920,170))
    im[170:210]=cv.resize(rail[:,:1920],(1920,40))
    im[210:821,:PANEL]=cv.resize(ground[:,:1360],(PANEL,611))
    for y in (210,515,820):
        cv.line(im,(0,y),(1919,y),white,3,AA)
    for base in (478,783):
        cv.line(im,(0,base+4),(PANEL,base+4),ink("ffe8d6"),3,AA)
        for i in range(-7,5):
            x=WALL+i*S
            cv.line(im,(x-9,base+28),(x+5,base+12),white,3,AA)
    return im


def microscope(im,base,lane,t,c,phase,zoom,settled,limit):
    cell=im[base-265:base+34,PANEL+2:]
    cell[:]=BG
    row=lane["s"]
    hit=0<=row["impact"]<t
    if settled:
        assert hit or row["jump"] and t>=max(row["passed"],row["landed"]+100)
        msg="BAR HIT" if hit else "VERIFIED JUMP"
        detail=(f'Contact step   /   {DT*row["impact"]:.3f}–{DT*(row["impact"]+1):.3f} s' if hit else
                f'Flight   /   {row["flight"]:.3f} s')
        text(cell,msg,350,124,53,RED if hit else MINT,.5,"BlackItalic")
        text(cell,detail,350,207,32,white,.5,"Heavy")
        return
    # All coordinates are simultaneous. Both lenses use the same focal point,
    # magnification and grid. The tall box stays ten millimetres taller.
    mag=1360 if zoom else min(limit,179 if phase else 255)
    y0=205+.41*mag if zoom else 277
    origin=np.asarray([351.,y0])
    p=lane["p"][t]*[mag,-mag]+origin
    spacing=.01 if zoom else .1
    for k in range(-30,31):
        x=round(351+k*spacing*mag)
        cv.line(cell,(x,0),(x,300),GRID,1)
    for k in range(80):
        y=round(y0-k*spacing*mag)
        cv.line(cell,(0,y),(707,y),GRID,1)
    if not zoom:
        cv.line(cell,(0,277),(707,277),white,2,AA)
    flag=RED if hit else gold
    top=round(y0-row["height_cm"]*mag/100)
    a=round(.055*mag)
    cv.rectangle(cell,(351-a,top),(351+a,round(y0)),flag,-1)
    cv.line(cell,(351-a,top),(351+a,top),white,2,AA)
    for i in range(18):
        y=top+int(i*max(.04*mag,12))+8
        if y>min(298,y0-5):
            break
        cv.line(cell,(351-a+2,y+4),(351+a-2,y-2),navy,3,AA)
    for j in (4,5,1,2,6,3):
        x,y=map(point,p[j])
        rad=round(lane["r"][j]*mag)
        col=c if j in (3,6) else ink("708aaa")
        cv.line(cell,x,y,col,2*rad,AA)
        for u in (x,y):
            cv.circle(cell,u,rad,col,-1,AA)
        if j in (3,6):
            cv.line(cell,x,y,navy,max(2,round(.42*rad)),AA)
            cv.circle(cell,x,max(2,round(.19*rad)),white,-1,AA)
    chip(cell,"1 CM GRID" if zoom else "10 CM GRID",4,6,193,white,navy,20)
    sep=lane["clearance"][t]*1000
    tag="CONTACT" if hit else f"{sep:.1f} mm" if sep<=125 else "FEET"
    chip(cell,tag,492,6,207,RED if hit else gold,navy,21)


class Film:
    def __init__(self):
        self.first,self.fixed,self.correct=races()
        self.frames,self.tones,self.stills=timeline()
        self.bg=background()
        self.cache={}
        self.proof=plain(dict(source=SOURCE,weights=sha(spec("walk",SOURCE)[0]),key=KEY,dt=DT,
                              traces=[r["info"] for r in (self.first,self.fixed,self.correct)],
                              timeline=self.frames))

    def frame(self,i):
        phase,t,label,step=self.frames[i]
        if label in self.cache:
            return self.cache[label]
        im=self.bg.copy()
        zoom=bool(phase==0 and 2326<=t<=2352)
        marque(im,"ONE CENTIMETRE","THE IMPOSSIBLE OLYMPICS",714)
        chip(im,"TWO HEIGHTS" if phase==0 else "SAME HEIGHT",742,28,354,white,navy,27)
        chip(im,"READS 12 cm" if not phase else "TWO READINGS",1109,28,378,gold,navy,27)
        chip(im,"FREEZE" if not step else f"{step/10:.1f}× SPEED",1505,28,367,white,navy,27)
        chip(im,f"{DT*t:.3f} s",40,148,216,white,navy,22)
        chip(im,"SAME BIPED    /    SAME CLOCK",269,148,409,COLD,navy,21)
        chip(im,"DEV    /    81001",1596,148,284,white,navy,22)
        rows=(self.correct if phase else self.first,self.fixed)
        extent=max(abs(r["p"][t,[3,6],:,0]).max()+.06 for r in rows)
        for j,l in enumerate(rows):
            row=l["s"]
            base=478+j*305
            c=colors[j]
            a=l["p"][t]*[S,-S]+[WALL,base]
            hit=0<=row["impact"]<t
            done=bool(row["jump"] and t>=max(row["landed"]+100,row["passed"]))
            athlete(im,"walk",a,c,S,base,WALL+l["x"][t]*S,t*DT)
            draw_bar(im,WALL,base,row["height_cm"]/100,S,"hit" if hit else "clear" if done else None)
            microscope(im,base,l,t,c,phase,zoom,label in ("results","verdict"),324/extent)
            slash(im,-56,base-228,422,201,navy,41)
            text(im,f'BAR   {row["height_cm"]} cm',32,base-181,36,c,face="BlackItalic")
            text(im,f'Reads  {row["reading_cm"]} cm',32,base-125,30,white,face="Heavy")
            text(im,"FLOOR GAP",32,base-72,19,COLD)
            text(im,f'{max(0,l["z"][t])*100:.1f} cm',159,base-72,28,gold,face="BlackItalic")
        msgs={
            "ask":("Would one centimetre change the result?",
                   "Both copies see 12 cm. The real hurdles are 41 and 42 cm high. Watch the feet."),
            "crossing":("The bodies are still in exactly the same pose.",
                        "Both torsos have crossed the centre of the bar. The trailing foot still has to get over it."),
            "last":("One last identical pose. Will they both clear?",
                    "At this physics tick the closest gaps are 10.7 and 0.7 mm. What happens in the next two milliseconds?"),
            "impact":("The extra centimetre catches the blue runner.",
                      "The simulator records a contact during the step from 4.688 to 4.690 seconds."),
            "closest":("Orange squeezes through with 6.7 mm to spare.",
                       "The upper replay is at its smallest measured gap between the robot and the 41 cm box."),
            "results":("One jump counts. The other does not.",
                       "Now keep both boxes at 42 cm. What if we tell Orange the truth?"),
            "change":("This time both barriers are 42 cm high.",
                      "Same starting state. Orange sees the true height. Blue still reads 12 cm."),
            "response":("Same instant, different jumps.",
                        "Orange changes its commands as soon as it sees 42 cm. Blue makes the same contact as before."),
            "verdict":("With the correct reading, Orange clears 42 cm.",
                       "This test concerns one hurdle. All three runs ended in falls later on this course."),
            "motion":("Follow the trailing foot." if phase==0 else "One policy. One different reading.",
                      "Both lanes use the same scale. The right camera shows the physical shapes used for contact.")
        }
        title,body=msgs[label]
        text(im,title,62,900,49,gold if phase==0 else MINT,face="BlackItalic",width=1790)
        text(im,body,65,989,32,white,face="Heavy",width=1790)
        if label!="motion":
            self.cache[label]=im
        return im

    def produce(self,preview):
        if preview:
            thumbs=[cv.resize(self.frame(i),(576,324),interpolation=cv.INTER_AREA) for i in self.stills]
            montage=np.vstack([np.hstack(thumbs[j:j+3]) for j in range(0,len(thumbs),3)])
            assert cv.imwrite(str(ROOT/"logs/preview-centimetre.jpg"),montage)
            print(self.stills,len(self.frames))
        else:
            encode(NAME,len(self.frames),self.frame,self.tones,stills=self.stills,evidence=self.proof)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preview",action="store_true")
    Film().produce(p.parse_args().preview)
