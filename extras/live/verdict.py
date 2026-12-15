"""Check the two filmed controllers on the paired first-bar block."""
import argparse
import csv
from collections import defaultdict
from statistics import mean
import numpy as np
import cv2 as cv
from lens_extra import (MINT,CHARCOAL,COLD,AA,athlete,chip,colors,gold,navy,marque,
                        ink,slash,turf,typefit as txt,white,draw_bar)
from marker import DECISIONS
from bar_film import RunFilm
from movies_extra import encode
from practice import OUT,ROOT,sha
from compare import KEYS,DEST
from findings import rows

FRAMES=420
CAPTURES=(25,161,284,396)


def check(task,preview=False):
    path=(OUT/"examples"/DECISIONS[task]) if preview else (DEST/"cue1")
    keys=sorted(set(int(r["key"]) for r in rows(path/"paired.csv") if r["task"]==task)) if preview else KEYS
    groups=defaultdict(dict)
    source=None
    for r in rows(path/"branches.csv"):
        if r["task"]!=task or (not preview and r["label"]!="film"):
            continue
        if source is None:
            source=r["source"]
        assert r["source"]==source and r["complete"]=="1"
        g=groups[int(r["key"])]
        assert r["branch"] not in g
        g[r["branch"]]=r
    assert sorted(groups)==keys
    gaps=[]
    correct=low=plus=minus=0
    for key,g in groups.items():
        assert len(g)==10 and len({r["pre"] for r in g.values()})==1
        a,b=g["high"],g["under"]
        assert a["height_cm"]==b["height_cm"]=="40" and a["collision"]==b["collision"]=="1"
        assert a["reading_cm"]=="40" and b["reading_cm"]=="12"
        correct+=int(a["jump"])
        low+=int(b["jump"])
        plus+=int(a["jump"]>b["jump"])
        minus+=int(a["jump"]<b["jump"])
        x,y=g["mark40"],g["mark12"]
        assert x["collision"]==y["collision"]=="0" and x["jump"]==y["jump"]==""
        gaps.append(100*(float(x["peak_gap"])-float(y["peak_gap"])))
    assert plus-minus==correct-low
    if not preview:
        summary=[r for r in rows(OUT/"analysis"/"cues.csv")
                 if r["label"]=="film" and r["task"]==task and r["subset"]=="all" and r["gate"]=="1"]
        [s]=summary
        assert s["source"]==source and int(s["n"])==len(keys)==100
        assert round(float(s["high_jump"])*len(keys))==correct
        assert round(float(s["under_jump"])*len(keys))==low
        assert int(s["benefit_positive"])==plus and int(s["benefit_negative"])==minus
        assert abs(float(s["gap_cm"])-mean(gaps))<1.e-8
    return dict(task=task,source=source,preview=preview,correct=correct,low=low,plus=plus,minus=minus,
                delta=mean(gaps),total=len(keys),branches_hash=sha(path/"branches.csv"))


class Card:
    def __init__(self,task,preview):
        self.s=check(task,preview)
        self.task=task
        self.key=81001
        clip=RunFilm(OUT/"examples"/DECISIONS[task],task,self.key)
        assert clip.modelname==self.s["source"]
        bar=clip.rows["high"]
        assert bar["jump"]=="1" and int(bar["height_cm"])==40
        time=clip.times["high"]["cross"]
        self.s["still"]=dict(key=self.key,branch="high",tick=time,digest=bar["digest"])
        # Snapshot at the real crossing on the original filmed approach.
        base=795
        s=331 if task=="cat" else 292
        anchor=422
        im=turf(0,anchor,s,base)
        x0=anchor-float(bar["bar"])*s
        p=clip.get_pose("high",time)*[s,-s]+[x0,base]
        x=x0+s*(clip.positions["high"][time,0]-clip.env.x0)
        athlete(im,task,p,colors[1],s,base,x,time*clip.dt)
        draw_bar(im,anchor,base,.4,s,"clear",True)
        clip.env.close()
        slash(im,807,0,1460,1080,gold,149)
        slash(im,815,0,1460,1080,navy,149)
        body="CAT" if self.task=="cat" else "BIPED"
        marque(im,"DID THE READING HELP?",subtitle="THE HEIGHT TEST    /    "+body,length=884)
        chip(im,"FILMED START    /    81001",49,138,365,white,navy,24)
        badge="PREVIEW" if preview else "PAIRED TEST"
        chip(im,f"{badge}    /    {self.s['total']} STARTS",1035,77,508,navy,gold,26)
        txt(im,"One real 40 cm bar",1039,202,62,white,face="BlackItalic",width=780)
        txt(im,"Verified jumps by the same frozen "+("cat" if task=="cat" else "biped"),1040,281,32,COLD,face="Heavy",width=796)
        txt(im,"Told 12 cm",1040,405,39,colors[0],face="BlackItalic")
        txt(im,"Told 40 cm",1040,623,39,colors[1],face="BlackItalic")
        for y in [488,706]:
            slash(im,1033,y-20,761,40,ink("264369"),12)
        cv.line(im,(1009,808),(1807,808),ink("3c6087"),2,AA)
        self.base=im

    def frame(self,i):
        im=self.base.copy()
        n=self.s["total"]
        for j,(field,o,y) in enumerate((("low",20,488),("correct",98,706))):
            value=self.s[field]
            if i>=o:
                u=min(1.,(i-o)/44)
                if value:
                    width=round(760*value/n*(u*u*(3.-2*u)))
                    if width:
                        slash(im,1033,y-20,width+8,40,colors[j],min(9,width))
                txt(im,f"{value} / {n}",1793,y-86,63,white,1.,"BlackItalic",381)
        if i>=157:
            txt(im,f"Accurate reading helped on {self.s['plus']} starts",1009,862,36,MINT,face="Black",width=818)
            txt(im,f"and hurt on {self.s['minus']}. The rest tied.",1009,917,33,white,face="Heavy",width=823)
        if i>=203:
            chip(im,"WITHOUT THE BAR",46,948,301,navy,gold,23)
            txt(im,f"{self.s['delta']:+.1f} cm",375,969,45,MINT,face="BlackItalic")
            txt(im,"Mean change in peak floor gap with the higher reading",52,1035,25,white,face="Heavy",width=720)
        return im

    def make(self):
        name="verdict-"+self.task
        if self.s["preview"]:
            im=self.frame(FRAMES-1)
            cv.imwrite(str(ROOT/"logs"/("preview-"+name+".jpg")),im,[cv.IMWRITE_JPEG_QUALITY,96])
            return
        encode(name,FRAMES,self.frame,[(0,"intro"),(20,"tick"),(98,"tick"),(203,"end")],
               stills=CAPTURES,evidence=self.s)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preview",action="store_true",help="Use recorded examples only, skip final data")
    a=p.parse_args()
    if not a.preview:
        from compare import verify
        verify()
    for task in DECISIONS:
        Card(task,a.preview).make()
