"""A preassigned examination. All three athletes run without the expert present."""
from pathlib import Path
from tempfile import TemporaryDirectory
from math import sin, cos

import cv2 as cv
import numpy as np
import torch

from clinic import stage as s, replicate as study
from clinic.stage import (text, title, slash, chip, curve, colors, badge, stat, gold, white,
                          navy, ICE, COLD, MINT, RED, SHADOW, AA)

ARMS = ("frozen", *study.NATIVE)
SEED, KEY = study.pairs.PEERS[0], study.pairs.STARTS[0]
TONES = (colors[0], colors[1], colors[2])
TITLES = ("Graduate", "Watch", "Ask")
ROOT = study.BASE/"paired"


def roster(history):
    cells = {}
    for a, age in zip(ARMS, (0,32,32), strict=True):
        subset = [x for x in history if x["arm"]==a and int(x["mark"])==age]
        cells[a] = {(int(x["parent"]), int(x["key"])):x for x in subset}
        assert len(cells[a]) == len(subset) == len(study.pairs.PEERS)*len(study.pairs.STARTS)
    return cells


def recreate(td, original, policies):
    paths = {"frozen": original}
    for a in study.NATIVE:
        # The Academy actor cache is keyed by path. A distinct file per network is essential.
        src = Path(td)/f"{a}-{SEED}.pt"
        assert not src.exists() and policies[a][study.sight.FIRST].shape==(64,64)
        torch.save(policies[a], src)
        paths[a] = src
    assert len(set(paths.values())) == len(paths)
    runners = []
    for name, label, tone in zip(ARMS, TITLES, TONES, strict=True):
        row, _, body = study.trial(paths[name], "race", KEY)
        q = body.trace[:row["stop"]+1].copy()
        row["trace"] = study.digest(q)
        runners.append(s.Run(label, row, q, tone))
    assert len({w.data["trace"] for w in runners})==3
    return runners


def authenticate():
    evidence = study.check(ROOT,"paired")
    study.verify_repeat(ROOT,evidence,ROOT/"verdicts")
    cells = roster(evidence)
    with TemporaryDirectory() as temp, np.load(ROOT/"students.npz", allow_pickle=False) as z:
        actors = {v["arm"]:study.restore(z,v) for v in study.read(ROOT/"roster.csv")
                  if int(v["parent"])==SEED and v["arm"] in study.NATIVE}
        with study.c.Students(seed=SEED) as group:
            before, _ = group.source("academy",128)
            runs = recreate(temp, before, actors)
    scores = {}
    for athlete, a in zip(runs, ARMS, strict=True):
        original = cells[a][SEED,KEY]
        for field in ("key","stop","hit","prefix","status","success","trace"):
            assert original[field]==str(athlete.data[field]), (a,field)
        scores[a] = [sum(int(cells[a][j,k]["success"]) for k in study.pairs.STARTS)
                     for j in study.pairs.PEERS]
    for a in ARMS:
        row, = [v for v in study.read(ROOT/"overall.csv")
                if v["arm"]==a and int(v["round"]) in (0,32)]
        assert sum(scores[a])==int(row["legal"])
    return runs, scores


def header(im,k,rate):
    slash(im,1518,0,462,109,navy,37)
    text(im,rate,1591,54,25,gold,.5,"BlackItalic",116)
    text(im,f"{k*.002:.3f} s",1871,54,42,white,1.,"BlackItalic",199)


def schedule(im,x,y,kind,i):
    shares = [study.ad.mix(kind,k) for k in range(1,33)]
    w = 32
    for j, share in enumerate(shares):
        xpos = x+w*j
        h = int(58*curve((i-2*j)/12))
        if h:
            bottom = round(h*share)
            cv.rectangle(im,(xpos,y+58-h),(xpos+w-4,y+58),colors[2],-1)
            if bottom:
                cv.rectangle(im,(xpos,y+58-bottom),(xpos+w-4,y+58),colors[1],-1)
        if j in (0,3,7,15,23,31):
            text(im,str(j+1),xpos+14,y+88,22,COLD,.5,"Black")


def gauge(im, x, base, theta):
    """Align the white needle with the recorded torso and show the 1 radian stop rule."""
    centre = (x, base-53)
    tip = lambda a, r: (round(centre[0]+sin(a)*r),round(centre[1]-cos(a)*r))
    cv.line(im,tip(-1.,92),centre,RED,3,AA)
    cv.line(im,tip(1.,92),centre,RED,3,AA)
    cv.ellipse(im,centre,(80,80),0,-147.296,-32.704,COLD,3,AA)
    cv.line(im,centre,tip(0.,94),SHADOW,3,AA)
    tint = RED if abs(theta)>=1. else white
    cv.line(im,centre,tip(theta,88),tint,8,AA)
    cv.circle(im,centre,9,tint,-1,AA)
    text(im,f"{abs(theta):.3f} rad",x,base-21,25,tint,.5,"BlackItalic")


class Lesson:
    def __init__(self, runs):
        self.track = s.Track(runs)
        self.close = s.Track(runs[1:],night=True)
        self.go = 386
        self.end = self.go+(self.track.last+9)//10
        self.zoom = self.end+96
        first, demo, pupil = runs
        assert first.stop<demo.stop and first.x[-1]<6 and demo.ok
        assert pupil.hit==-1 and pupil.data["prefix"]==2
        self.cross = pupil.stop
        assert self.cross<demo.stop and pupil.x[-1]<20
        assert np.abs(pupil.q[:self.cross,2]).max()<1.<=abs(pupil.q[-1,2])
        assert .8<pupil.q[-1,1]<2.
        self.back = self.cross-395
        self.moment = self.zoom+198
        self.tally = self.moment+119
        self.total = self.tally+343

    def opening(self,i):
        im = s.dark()
        title(im,"ASK THE COACH","HURDLES    /    ASSISTED PRACTICE")
        badge(im,110,168,470,"THE EXPERIMENT",gold)
        text(im,"Watch a champion or ask for advice?",110,290,76,white,0.,"BlackItalic",1710)
        text(im,"Two copies of the same graduate. Each gets 262,144 answers from Spring.",113,381,43,ICE,width=1710)
        if i<153:
            text(im,"Who controls the legs during practice?",115,497,39,gold,face="BlackItalic")
            chip(im,"Spring",922,461,252,navy,TONES[1],32)
            chip(im,"Student",1210,461,260,navy,TONES[2],32)
            for j,(desc,tag) in enumerate((("Watch","demo"),("Ask","query"))):
                y=617+j*157
                text(im,desc,119,y+27,47,white,face="BlackItalic")
                schedule(im,401,y,tag,i)
                text(im,"32 rounds",1703,y+30,30,COLD,.5)
            s.c.audience(im,"Each bar shows the chance of Spring making the move during that practice round.")
        else:
            for j, explanation in enumerate(("Before extra practice.", "Copies Spring on Spring’s own runs.",
                                             "Learns Spring’s answers on its own attempts.")):
                y = 512+j*148
                slash(im,104,y-45,330,86,TONES[j],24)
                text(im,TITLES[j],268,y,40,navy,.5,"BlackItalic")
                text(im,explanation,519,y,43,white,width=1240)
            s.c.audience(im,"Spring leaves the stadium. Which student will clear all three bars?")
        return im

    def race(self,i):
        k = min(self.track.last,max(0,(i-self.go)*10))
        im = self.track.paint(k,list(zip(("BEFORE", "DEMONSTRATIONS", "QUESTIONS"),TONES,strict=True)))
        title(im,"ASK THE COACH",f"STUDENT {SEED}    /    START {KEY}")
        header(im,k,"READY" if i<self.go else "1x" if i<self.end else "HOLD")
        if i<self.go:
            chip(im,"GET READY     /     "+str(1+(self.go-i-1)//25),714,142,493,gold,navy,33)
        elif i<self.end:
            chip(im,"SAME START    /    NO TEACHER    /    THREE CLEAN JUMPS",418,142,1084,white,navy,27)
        else:
            chip(im,self.track.ruling(),408,141,1104,gold,navy,34)
        s.c.audience(im,"All three use the original 64 measurements. No extra information is available during the race."
                     if i<self.end else "Watch won this start. Did Ask touch the last hurdle?")
        return im

    def detail(self,i):
        k = min(self.cross,self.back+(i-self.zoom)*2)
        im = s.surface(150.,1463.-20.*150.,2,True)
        title(im,"THE LAST STRIDE","TORSO TILT    /    LIMIT 1 RADIAN")
        header(im,k,"1/5x" if k<self.cross else "HOLD")
        chip(im,"A FALL CAN END THE RACE BEFORE CONTACT",455,142,1010,white,navy,30)
        chip(im,"22 cm",1390,268,146,white,navy,24)
        where, h = self.close.bars[-1]
        assert where==20 and h==.22
        for w,y in zip(self.close.runs,self.close.bases,strict=True):
            base = y+11
            origin = 1463.-20.*150.
            s.draw_bar(im,1463,base,h,150.)
            s.c.render_body(im,(w.q,w.body),k,base,origin,150.,w.color)
            slash(im,-15,y-199,325,204,navy,20)
            text(im,w.title,143,y-165,32,w.color,.5,"BlackItalic")
            gauge(im,143,y+12,float(w.q[k,2]))
        delta = where-self.close.runs[1].x[-1]
        s.c.audience(im,"Red lines mark the tilt limit. The white needle follows the athlete’s torso." if k<self.cross else
                     f"Ask tilted past the limit. Its torso was still {delta:.2f} m short of the bar.")
        return im

    def frame(self,i):
        if i<self.go-75:
            return self.opening(i)
        if i<self.zoom:
            return self.race(i)
        if i<self.tally:
            return self.detail(i)
        return self.totals(i-self.tally)


class Film(Lesson):
    name = "Ask_the_Coach"

    def __init__(self):
        runs, self.scores = authenticate()
        super().__init__(runs)
        self.evidence = dict(seed=SEED, start=KEY, data=s.sha(ROOT/"published.json"),
                             rules=s.sha(study.BASE.parent/"TRANSFER.md"), scores=self.scores,
                             cases=[dict(trace=w.data["trace"],result=w.data["status"],tick=w.stop) for w in runs])
        self.beats = [(0,"intro"),(self.go-75,"tick"),(self.go-50,"tick"),(self.go-25,"tick"),
                      (self.go,"go"),(self.end,"end"),(self.zoom,"intro"),(self.moment,"tick"),
                      (self.tally,"intro"),(self.tally+137,"end")]
        self.stills = [124,234,self.go-7,self.go+128,self.end-72,self.end+68,self.zoom+5,
                       self.zoom+136,self.moment+68,self.tally+86,self.tally+199,self.total-17]

    def totals(self,i):
        im = s.dark(True)
        title(im,"ASK THE COACH","ALL 12 STUDENTS    /    48 STARTS EACH")
        badge(im,115,163,486,"LEGAL FINISHES",gold)
        text(im,"What happened across the field?",113,286,69,white,0.,"BlackItalic",1630)
        total = len(study.pairs.PEERS)*len(study.pairs.STARTS)
        for j, a in enumerate(ARMS):
            y = 414+j*114
            text(im,TITLES[j],121,y,45,TONES[j],face="BlackItalic")
            stat(im,sum(self.scores[a]),total,TONES[j],i-j*14,502,y-14,width=985)
        for j, seed in enumerate(study.pairs.PEERS):
            x = 516+j*99
            for k,a in enumerate(ARMS[1:]):
                h = round(159*self.scores[a][j]/48.*curve((i-65-j*4)/42))
                cv.rectangle(im,(x+34*k,854-h),(x+34*k+25,854),TONES[k+1],-1)
            text(im,str(seed),x+30,884,22,white,.5,"Black")
        text(im,"Each student",120,764,36,white,face="BlackItalic")
        text(im,"Out of 48",122,813,28,COLD)
        text(im,"Both used Spring’s labels in practice. All students ran alone.",120,1013,39,white,width=1700)
        return im


if __name__=="__main__":
    s.deliver(Film,"Two teaching styles with the same expert and the same number of answers.")
