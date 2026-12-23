"""Identical development reset. Only the readings change. No solid geometry in these lanes."""
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import sys

import cv2 as cv
import numpy as np

from cues import testbed as t, single, stride

root = Path(os.environ.get("OLYMPICS_CLINIC_EXTRAS",t.HERE.parent)).resolve()
if not (root/"clinic/stage.py").is_file():
    raise FileNotFoundError("For the film set OLYMPICS_CLINIC_EXTRAS to the hurdle-clinic extras directory")
assert t.sha(root/"clinic/stage.py")=="a28708f6f954c4087a1e91293843352db90c89153f8511673c4a8e4ed00656cf"
sys.path.append(str(root))
from clinic import stage as s
from clinic.stage import AA, colors, navy, white, gold, text, COLD, MINT, slash, chip

MODE = ("flat8","flat12","cue12")
LABEL = ("8 s clock","12 s clock","12 s + cues")
TONES = (colors[0],colors[2],colors[1])
TITLE = "THE INVISIBLE HURDLE"
KEY = t.KEYS24[0]


def load():
    records = {r["mode"]:r for r in single.c.inspect(stride.FOLDER/"first") if int(r["key"])==KEY}
    with TemporaryDirectory() as tmp:
        path = stride.runner(tmp)
        case = {m:t.integrate(path,KEY,m) for m in t.BASIC}
    t.matched(case)
    for m,a in case.items():
        for k in ("actions","poses","inputs"):
            assert a.row[k]==records[m][k]
    return [case[m] for m in MODE]


def meta(im,note,tick,detail=False):
    s.title(im,TITLE,note)
    chip(im,("0.2x    " if detail else "REAL TIME    ")+f"{tick*.002:.3f} s",1515,31,374,white,navy,27)


def label(im,y,i,info,wide=295):
    slash(im,-32,y-139,wide+32,125,navy,28)
    text(im,LABEL[i],26,y-104,37,TONES[i],face="BlackItalic",width=wide-58)
    text(im,info,27,y-54,30,white,width=wide-56)


def marker(im,p,y,h,scale):
    # Only visible while the actor actually receives a local reading.
    x = round(p)
    if 10<x<1910:
        for u in range(0,117,21):
            cv.line(im,(x,y-u),(x,y-u-10),gold,4,AA)
        top = round(y-h*scale)
        cv.line(im,(x-15,top),(x+15,top),gold,4,AA)
        cv.circle(im,(x,y-131),9,gold,-1,AA)


def yard(im,origin,scale,ys):
    for k in range(31):
        p = round(origin+k*scale)
        if 0<=p<1920:
            for y in ys:
                cv.line(im,(p,y+10),(p,y+27 if k%2==0 else y+21),white,3,AA)
            if 76<p<1844 and k in (0,3,6,9,13,16,20,24,28):
                chip(im,f"{k} m",p-56,268,112,navy,gold if k==16 else white,23)
            if k in (0,16):
                cv.line(im,(p,330),(p,925),white,3,AA)


class Film:
    name = "The_Invisible_Hurdle"
    go = 215
    zoom = go+468
    board = zoom+425
    total = board+327

    def __init__(self):
        self.runs = load()
        self.body = [(a.poses,s.poses(a.poses)) for a in self.runs]
        self.on = self.runs[2].row["first"]*4
        self.fall = self.runs[1].row["stop"]
        self.finish = self.runs[2].row["stop"]
        assert self.on<self.fall<self.finish==4000
        self.evidence = dict(seed=4101,start=KEY,unit=128,physical_bars=0,
                             results=t.sha(stride.FOLDER/"summary/results.csv"),
                             cases=[{k:v for k,v in w.row.items() if k in ("mode","poses","inputs","weights","actions")}
                                    for w in self.runs])
        self.beats = [(0,"intro"),(self.go-50,"tick"),(self.go,"go"),(self.go+400,"end"),
                      (self.zoom,"intro"),(self.zoom+45,"tick"),(self.board,"intro"),(self.board+145,"end")]
        self.stills = [138,self.go+23,self.go+101,self.go+139,self.go+388,self.zoom+65,
                       self.zoom+260,self.zoom+305,self.zoom+397,self.board+208]
        self.data = {r["mode"]:r for r in single.read(stride.FOLDER/"summary/results.csv") if r["unit"]=="128"}
        self.look = s.dark()

    def intro(self,i):
        im = self.look.copy()
        s.title(im,TITLE,"SELECTED CASE    /    COACH 4101")
        s.badge(im,115,163,439,"CLASSROOM CHALLENGE",gold)
        text(im,"Which runner will stay upright?",109,295,78,white,face="BlackItalic",width=1700)
        text(im,"Same brain. Same starting pose. Three empty lanes.",115,397,43,COLD)
        for j,entry in enumerate(("Flat-running observations","Change only the clock","Add readings for three imaginary hurdles")):
            y = 535+j*134
            if i<j*18:
                continue
            slash(im,105,y-50,1705,104,navy,22)
            text(im,LABEL[j],156,y,46,TONES[j],face="BlackItalic")
            text(im,entry,623,y,40,white,width=1140)
        s.c.audience(im,"Every lane gets eight seconds of real time. Can the runner reach 16 metres?")
        return im

    def show(self,tick):
        scale = 99.-49.*s.curve((tick-1450)/2150.)
        origin = 395.
        im = s.surface(scale,origin,3,False)
        ys = (488,687,887)
        yard(im,origin,scale,ys)
        meta(im,"COACH 4101   /   START 411000   /   NO BARS",tick)
        for j,(a,y) in enumerate(zip(self.runs,ys,strict=True)):
            k = min(a.row["stop"],tick)
            if j==2 and k<self.finish:
                z = a.obs[k//4]
                if z[22]:
                    p = a.poses[k//4*4,0]+z[23]*2.
                    marker(im,origin+p*scale,y,z[24]/3.,scale)
            x = s.c.render_body(im,self.body[j],k,y,origin,scale,TONES[j])
            label(im,y,j,("FELL   " if tick>=a.row["stop"] and a.row["fall"]>=0 else "")+f"{x:.2f} m")
        if tick<self.on:
            msg = "Watch the two lower runners. They share a clock and start with identical movements."
        elif tick<self.fall:
            msg = "Gold marks a sensor reading. There is nothing solid to jump over."
        else:
            msg = "The clock shifts the fall. Only the runner with obstacle readings stays up on this start."
        s.c.audience(im,msg)
        return im

    def detail(self,i):
        tick = self.on-90+2*i if i<45 else min(self.fall,self.on+max(i-96,0)*2)
        scale = 167.
        origin = 925.-scale*(self.body[1][0][tick,0]+self.body[2][0][tick,0])/2.
        ys = (593,893)
        im = s.surface(scale,origin,2,True)
        yard(im,origin,scale,ys)
        tag = "APPROACH" if i<45 else "FIRST CUE   /   HOLD" if i<=96 else (
            "FALL   /   HOLD" if tick==self.fall else "SAME INSTANT   /   NO BARS")
        meta(im,tag,tick,True)
        for j,y in enumerate(ys,1):
            a = self.runs[j]
            if j==2 and a.obs[tick//4,22]:
                marker(im,origin+6*scale,y,a.bars[0][1],scale)
            x = s.c.render_body(im,self.body[j],tick,y,origin,scale,TONES[j])
            label(im,y,j,f"{x:.2f} m")
            h = a.poses[tick,1]
            x = round(origin+x*scale)
            u,v = x+181,round(y-h*scale)
            cv.line(im,(x+26,v),(u,v),white,2,AA)
            cv.line(im,(u,v),(u,y),white,3,AA)
            cv.line(im,(u-16,y),(u+16,y),white,3,AA)
            chip(im,f"Torso   {h:.3f} m",u+16,(v+y)//2-27,336,TONES[j],navy,29)
        msg = ("Identical motion right up to the first reading." if i<=96 else
               "The cue changes the stride before the invisible 6 m hurdle." if tick<self.fall else
               "The upper runner drops below the 0.80 m torso limit.")
        s.c.audience(im,msg)
        return im

    def end(self,i):
        im = self.look.copy()
        s.title(im,TITLE,"COACH 4101    /    24 MATCHED STARTS")
        text(im,"Did they need a longer clock?",107,214,73,white,face="BlackItalic")
        text(im,"Same eight seconds on empty ground in every test.",112,315,42,COLD)
        for j,name in enumerate(("Clock input","Obstacle cues","Reached 16 m","Passed full test")):
            text(im,name,309+j*434,448,35,gold,.5,"BlackItalic")
        for j,m in enumerate(t.BASIC):
            y = 547+94*j
            slash(im,93,y-39,1732,84,navy,24)
            a = self.data[m]
            on = m.startswith("cue")
            words = [("12 s" if m.endswith("12") else "8 s"),"ON" if on else "OFF",
                     f"{a['reach16']} / 24",f"{a['flat_pass']} / 24"]
            for k,z in enumerate(words):
                if k<2 or i>j*15+7:
                    text(im,z,309+k*434,y,44,MINT if on and k>0 else white,.5,"BlackItalic")
        s.c.audience(im,"Full test means staying upright for eight seconds and covering at least 16 m.")
        return im

    def frame(self,i):
        if i<self.go:
            return self.intro(i)
        if i<self.zoom:
            return self.show(min((i-self.go)*10,4000))
        if i<self.board:
            return self.detail(i-self.zoom)
        return self.end(i-self.board)


if __name__=="__main__":
    s.deliver(Film,"A hurdler, three empty lanes and one changed observation.")
