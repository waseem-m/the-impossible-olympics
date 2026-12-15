"""Illustrate how a solid barrier affects motion under identical actions."""
from functools import lru_cache
from pathlib import Path
import argparse
import json
import numpy as np
import cv2 as cv

from practice import ROOT,OUT,sha
from lens_extra import (still,marque,chip,typefit as txt,draw_bar,board,athlete,
                        colors,RED,COLD,MINT,navy,white,AA,slash,gold)
from movies_extra import encode

N=352
FRAMES=[0,136,164,226,281,340]


@lru_cache(2)
def mat():
    raw=still(0)
    bg=raw.copy()
    bg[:278]=cv.resize(raw[:520],(1920,278))
    bg[278:923]=cv.resize(raw[551:870],(1920,645))
    for y in (281,601,920):
        cv.line(bg,(0,y),(1919,y),white,3,AA)
    return bg


def case(body):
    d=OUT/"high-impact"
    meta=json.loads((d/f"{body}.json").read_text())
    with np.load(d/f"{body}.npz") as data:
        pose=data["pose"]
        delta=data["delta"]
    im=mat()
    base=meta["contact_tick"]
    step=meta["dt"]
    x=meta["bar_x"]
    h=meta["height_cm"]/100
    index=0 if body=="cat" else 1
    label=("Jolt","Stride")[index]
    c=(colors[2],colors[0])[index]
    title=("CAT","BIPED")[index]
    scale=(170.,148.)[index]
    def shot(t):
        # Both bodies receive the exact same sequence of commands. The
        # difference in root x is held on screen 100 ms after contact.
        freeze=160<=t<210 or 230<=t<290
        shifted=(t-160-min(max(0,t-160),50)-min(max(0,t-230),60))*.005
        j=min(len(pose)-1,base+round(shifted/step))
        # A shared tracking origin keeps the first approach out of
        # the two lane captions. Only the camera moves.
        leftmost=float(pose[j,:,:,:,0].min())
        px=round(max(1108,426+scale*(x-leftmost)))
        origin=px-scale*x
        k=im.copy()
        marque(k,title+"    /    CONTACT TEST")
        chip(k,"IDENTICAL COMMANDS",928,27,470,white)
        slash(k,1480,-4,500,106,navy,43)
        txt(k,"FALL" if j==len(pose)-1 and index else "FREEZE" if freeze else "¼ SPEED",1551,48,26,gold)
        txt(k,f"{(j-base)*step:+.2f} s",1861,48,33,white,1.,"BlackItalic")
        chip(k,f"{label.upper()}    /    START 81001",667,176,586,white,navy,24)
        for a,y in enumerate((558,878)):
            for tick in range(-7,6):
                xx=round(px+tick*scale)
                cv.line(k,(xx-11,y+25),(xx+9,y+25),white,3,AA)
            cv.line(k,(0,y+3),(1919,y+3),COLD,2,AA)
            p=pose[j,a]*[scale,-scale]+[origin,y]
            root=float(p[0,:,0].mean())
            athlete(k,body,p,c if a==0 else COLD,scale,y,root,j*step)
            if a==0:
                draw_bar(k,px,y,h,scale,"hit" if j>=base else None)
            else:
                for v in range(round(y-h*scale),y-4,10):
                    cv.line(k,(px,v),(px,v+4),white,2,AA)
            slash(k,-28,y-210,415,120,navy,34)
            txt(k,("SOLID  /  38 cm","NO BARRIER")[a],26,y-166,32,c if not a else COLD,face="BlackItalic")
            txt(k,("Contact" if j>=base else "Approaching") if not a else "Same controls",26,y-120,24,white,face="Heavy")
        dx=round(float(delta[j,0])*100,1) or 0.
        board(k,f"{dx:+.1f} cm","TORSO DIFFERENCE",74,RED if j>=base else white)
        board(k,f"{delta[j,1]:+.2f} m/s","FORWARD VELOCITY",545,white)
        message=("Both bodies start together. Only one has a barrier." if j<base else
                 "Impact slows Jolt down." if not index else
                 "The torso tips forward. Watch the foot catch.")
        txt(k,message,1006,995,32,white,face="Heavy",width=838)
        txt(k,"Solid lane minus unobstructed lane",1007,1044,21,COLD)
        return k
    return meta,shot


def main(preview=False):
    cases=[case(a) for a in ("cat","walk")]
    data=[m for m,f in cases]
    def image(i):
        return cases[i//N][1](i%N)
    if preview:
        frames=[cv.resize(image(i+j*N),(480,270),interpolation=cv.INTER_AREA) for j in range(2) for i in FRAMES]
        cv.imwrite(str(ROOT/"logs/contacts.jpg"),np.vstack([np.hstack(frames[k:k+3]) for k in range(0,12,3)]))
        return
    beats=[(t+j*N,z) for j in range(2) for t,z in [(0,"intro"),(160,3),(230,"tick")]]
    encode("collision-test",2*N,image,beats,stills=(167,N+241),evidence=data)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--preview",action="store_true")
    main(p.parse_args().preview)
