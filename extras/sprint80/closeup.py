"""Replay two first-hurdle probe triplets on a shared clock."""
import csv
import sys
import numpy as np
import cv2 as cv
import mujoco as mj
from track import BASES, TOP, backdrop
from extra_screen import concept_free
from lens_extra import (snapshot,colors,chip,slash,typefit as txt,athlete,marque,
                        navy,white,gold,draw_bar,MINT,RED,AA)
from movies_extra import encode
from sprint80.race import race, ROOT, layout

KEY=253000
BLOCK=670
HEIGHTS=(12,40)
READ=(12,26,40)


class Split:
    def __init__(self):
        self.lanes={}
        self.proof=[]
        with (ROOT/"probes.csv").open() as f:
            rows=[r for r in csv.DictReader(f) if int(r["key"])==KEY and r["bar"]=="1" and r["ghost"]=="0"]
        for h in HEIGHTS:
            for v in READ:
                heights=layout(KEY,"wide")
                heights[0]=h
                _,e=race("vault",KEY,heights,[v]+heights[1:])
                row,=[r for r in rows if int(r["height"])==h and int(r["read"])==v]
                bar=e.detail[0]
                end=int(row["exit"]) if bar["jump"] else e.stop
                assert bar["jump"]==int(row["jump"]) and int(row["entry"])==234
                assert end>234 and (bar["hit"]>=0 or e.trace[end-1,0]-e.x0<14<=e.trace[end,0]-e.x0)
                self.lanes[h,v]=(e,mj.MjData(e.model),bar,end)
                self.proof.append(row)
        self.cache={}

    def frame(self,i):
        h=HEIGHTS[i//BLOCK]
        f=i%BLOCK
        t=234+max(0,min(210,(f-100)//2))
        after=f>=520
        if (h,t,after) in self.cache:
            return self.cache[h,t,after]
        im=np.empty((1080,1920,3),np.uint8)
        scale=105
        cam=10.
        backdrop(im,0,cam,scale,t/100,False)
        concept_free(im,0,cam)
        marque(im,f"ONE REAL {h} cm HURDLE",subtitle="THE HEIGHT TEST    /    VAULT")
        chip(im,"FIRST BAR   /   START 253000",960,18,430,white,navy,22)
        chip(im,"1/4 SPEED",1440,18,204,gold,navy,24)
        chip(im,f"{t/100:.2f} s",1655,18,228,white,navy,27)
        if f<100:
            chip(im,"Which reading gets there first?" if h==12 else "Raise the bar. Which jump still works?",
                 486,212,970,navy,gold,30)
        for x,label in [(680,"6 m"),(1520,"14 m")]:
            cv.line(im,(x,TOP),(x,941),white,3)
            chip(im,label,x-57,TOP-50,114,gold,navy,21)
        for y,v,color in zip(BASES,READ,colors):
            e,d,b,end=self.lanes[h,v]
            j=min(t,end)
            x=1100+(e.trace[j,0]-e.x0-10)*scale
            pose=snapshot(e.model,d,e.ids,e.trace[j],e.x0)
            status="clear" if b["jump"] and j>=b["check"] else "hit" if not b["jump"] and j>=end else None
            draw_bar(im,1100,y,h/100,scale,status)
            athlete(im,"cat",pose*[scale,-scale]+[50,y],color,scale,y,x,j/100)
            slash(im,-52,y-137,435,119,color,32)
            slash(im,-52,y-137,426,115,navy,32)
            txt(im,f"Reads {v} cm",30,y-100,34,color,face="BlackItalic")
            value="HIT" if status=="hit" else f"{(j-234)/100:.2f} s"
            txt(im,"8 m split     "+value,30,y-53,27,RED if status=="hit" else white)
            if after:
                title="Contact"
                if b["jump"]:
                    title=f'{b["flight"]:.2f} s in air'
                chip(im,title,1650,y-115,235,MINT if b["jump"] else RED,navy,24)
        if after:
            message=("The higher reading cost 0.12 s on this split. All three landed." if h==12 else
                     "On 40 starts, these readings gave 0, 12 and 35 verified jumps. One start never tells the whole story.")
        else:
            message="Same controller and approach. Only the reading changes. Each lane freezes at contact or 14 m."
        chip(im,"FIRST HURDLE",45,1005,309,navy,gold,24)
        txt(im,message,410,1029,28,white,width=1460)
        if f<100 or after:
            self.cache[h,t,after]=im
        return im


if __name__=="__main__":
    clip=Split()
    ids=[1,299,570,BLOCK+1,BLOCK+300,BLOCK+570]
    if "--preview" in sys.argv:
        a=[cv.resize(clip.frame(i),(635,357),interpolation=cv.INTER_AREA) for i in ids]
        cv.imwrite(str(ROOT/"split.jpg"),np.vstack([np.hstack(a[i:i+2]) for i in (0,2,4)]))
    else:
        encode("The_Cost_of_a_Jump",2*BLOCK,clip.frame,
               [(0,"intro"),(100,"go"),(520,"end"),(BLOCK,"intro"),(BLOCK+100,"go"),(BLOCK+520,"end")],
               destination=ROOT,stills=ids,evidence=clip.proof)
