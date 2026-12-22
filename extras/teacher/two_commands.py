"""Paired control signals at the first preassigned test. One athlete, three ways to remember."""
import csv
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np

from academy.exam import trial
from teacher import assembled as audit, assembly as study, relay, questions as q
from clinic import stage as s
from clinic.stage import AA, COLD, MINT, RED, SHADOW, colors, gold, navy, white, text, chip, slash


NAMES = ("Runner","Rewrite","Two heads")
MODES = ("rollback","questions-readout","questions-conditional")
COLOURS = (colors[0],colors[2],colors[1])
SEED,KEY = study.GROUP[0],study.GRADES[0]
TITLE = "TWO COMMANDS"


def fresh(paths, task, table):
    still = int(task=="stand")
    runners, facts = [],[]
    for name,tag,col in zip(NAMES,MODES,COLOURS,strict=True):
        path = paths[SEED,tag][still]
        ref, = [v for v in table if v["method"]==tag and v["skill"]==task and
                int(v["seed"])==SEED and int(v["key"])==KEY]
        assert ref["weights"]==path.stem and int(ref["stationary"])==still
        row,_,case = trial(path,task,KEY)
        history = case.trace[:row["stop"]+1].copy()
        digest = q.checksum([history])
        assert digest==ref["trace"] and row["status"]==ref["status"] and int(ref["stop"])==row["stop"]
        assert str(row["success"])==ref["success"]
        facts.append(dict(method=tag,weights=path.stem,trace=digest,**row))
        runners.append(s.Run(name,row,history,col))
    for v in runners[1:]:
        np.testing.assert_array_equal(v.q[0], runners[0].q[0])
    if not still:
        np.testing.assert_array_equal(runners[0].q,runners[2].q)
    return runners,facts


def both():
    audit.audit(study.HERE,audit.DEST)
    with gzip.open(audit.DEST/"scores.csv.gz","rt") as f:
        table = list(csv.DictReader(f))
    with TemporaryDirectory() as t:
        paths = study.students(study.HERE,Path(t))
        keep = paths[SEED,MODES[0]]
        change = paths[SEED,MODES[1]]
        split = paths[SEED,MODES[2]]
        assert keep[0]==keep[1]==split[0] and change[0]==change[1]
        assert len({*split,*change})==3
        stand,static = fresh(paths,"stand",table)
        race,travel = fresh(paths,"race",table)
    return stand, s.Track(race,night=True), dict(stand=static,race=travel)


def banner(im,t,task):
    s.title(im,TITLE,f"APPRENTICE {SEED}   /   START {KEY}")
    slash(im,1525,2,455,104,navy,26)
    text(im,task,1593,51,26,gold,0.,"BlackItalic",117)
    text(im,f"{t*.002:.2f} s",1870,53,40,white,1.,"BlackItalic",174)


def guide():
    im = s.dark(True)
    s.title(im,TITLE,"DEVELOPMENT    /    ONE APPRENTICE")
    text(im,"Can a hurdler also stand still?",97,209,80,white,face="BlackItalic",width=1750)
    text(im,"Spring taught the hurdles. The athlete’s own earlier selves teach balance and recovery.",
         102,341,38,COLD,face="Bold",width=1730)
    for i,why in enumerate(("Keep the runner unchanged.",
                            "Retrain its last layer for all commands.",
                            "Keep the running layer and train another for standing.")):
        y = 503+i*153
        slash(im,98,y-47,342,94,COLOURS[i],24)
        text(im,NAMES[i],267,y,42,navy,.5,"BlackItalic")
        text(im,why,496,y,40,white,face="Bold",width=1288)
    s.c.audience(im,"Two separate trials from reset. Who can pass both commands?")
    return im


def switch(f):
    im = s.dark()
    s.title(im,"THE SECOND OUTPUT","390 EXTRA WEIGHTS    /    TWO HEADS")
    text(im,"The command chooses the last layer.",104,212,65,white,face="BlackItalic",width=1702)
    text(im,"The runner already knows the command. We give a different ending to the same network.",
         107,331,34,COLD,face="Bold",width=1700)
    is_stand = f<133
    for i,word in enumerate(("Hold position","Run hurdles")):
        colour = COLOURS[2] if (i==0)==is_stand else SHADOW
        y = 529+224*i
        cv.polylines(im,[np.array([(712,644),(830,644),(954,y),(1031,y)],np.int32)],False,colour,10,AA)
        cv.polylines(im,[np.array([(1440,y),(1510,y),(1621,644)],np.int32)],False,colour,10,AA)
        slash(im,997,y-66,491,132,colour,29)
        ink = navy if colour==COLOURS[2] else COLD
        text(im,("STANDING","RUNNING")[i],1244,y-18,34,ink,.5,"BlackItalic")
        text(im,("Learned from older selves","Kept unchanged")[i],1244,y+29,25,ink,.5,"Bold")
    slash(im,92,559,678,169,navy,38)
    text(im,"SHARED NETWORK",427,602,39,white,.5,"BlackItalic")
    chip(im,"HOLD POSITION" if is_stand else "RUN HURDLES",202,645,453,gold,navy,27)
    slash(im,1580,571,263,146,navy,23)
    text(im,"6 MOTOR",1710,620,32,white,.5,"BlackItalic")
    text(im,"COMMANDS",1710,674,32,white,.5,"BlackItalic")
    s.c.audience(im,"When the race starts, Runner and Two heads must make every move identically.")
    return im


def position(lanes):
    left = min(-.84, *[float(r.body[...,0].min())-.24 for r in lanes])
    right = max(.92, *[float(r.body[...,0].max())+.24 for r in lanes])
    high = max(float(w.body[...,1].max())+.25 for w in lanes)
    scale = min(96.,1429./(right-left),166./high)
    origin = max(398.-left*scale, min(964.,1834.-right*scale))
    assert all(((v.body[...,0]*scale+origin)>346.).all() and
               ((v.body[...,0]*scale+origin)<1870.).all() for v in lanes)
    return scale,origin


def stationary(lanes, view, t):
    scale,origin = view
    im = s.surface(scale,origin,3,False)
    banner(im,t,"STAND")
    chip(im,"HOLD FOR 3 s    /    SETTLE INSIDE THE MARK FOR THE LAST 0.4 s",374,147,1172,white,navy,27)
    bounds = [round(origin+v*scale) for v in (-.6,.6)]
    chip(im,"120 cm",round(origin)-72,268,144,navy,gold,25)
    for j,(w,y) in enumerate(zip(lanes,(499,697,897),strict=True)):
        k = min(t,w.stop)
        cv.line(im,(bounds[0],y+12),(bounds[1],y+12),gold,8,AA)
        for x in bounds:
            cv.line(im,(x,y-2),(x,y+23),gold,5,AA)
        s.c.render_body(im,(w.q,w.body),k,y,origin,scale,w.color)
        current = round(origin+w.x[k]*scale)
        cv.line(im,(current,y+2),(current,y+22),white,5,AA)
        slash(im,-27,y-165,341,143,navy,23)
        slash(im,-24,y-165,338,7,w.color,3)
        text(im,NAMES[j],31,y-119,32,w.color,0.,"BlackItalic",242)
        if k<w.stop:
            name,ink = f"{w.x[k]:+.2f} m",white
        else:
            name,ink = ("PASS",MINT) if w.ok else ("FELL" if w.data["status"]=="fall" else "MISS",RED)
        text(im,name,31,y-64,38,ink,0.,"BlackItalic",245)
    s.c.audience(im,"Gold marks the position window. Spring’s student must also be quiet and upright.")
    return im


def score(rows,i):
    im = s.dark(True)
    s.title(im,"TWO COMMANDS","12 STUDENTS   /   48 MATCHED STARTS")
    text(im,"Could the same athlete do both?",102,207,73,white,face="BlackItalic",width=1700)
    text(im,"Each student gets both commands at the same reset in separate trials.",106,328,39,COLD,face="Bold")
    for j,heading in enumerate(("Balance","Hurdles","Both")):
        text(im,heading,732+407*j,459,38,gold,.5,"BlackItalic")
    for j,m in enumerate(MODES):
        y = 562+127*j
        slash(im,89,y-47,1721,103,navy,27)
        text(im,NAMES[j],145,y,42,COLOURS[j],face="BlackItalic")
        for col,task in enumerate(("stand","race","stand_race")):
            entry, = [r for r in rows if r["method"]==m and r["measure"]==task]
            assert int(entry["n"])==576
            passes = int(entry["passes"])
            x = 732+407*col
            if i>=j*9+col*6:
                text(im,f"{passes} / 576",x,y,40,white if col<2 else COLOURS[j],.5,"BlackItalic")
    s.c.audience(im,"Running is protected by design. Keeping balance still has to be learned.")
    return im


class Film:
    name = "Two_Commands"
    go = 311
    explain = go+150+95
    run = explain+266

    def __init__(self):
        self.lanes,self.race,records = both()
        self.zoom = position(self.lanes)
        self.results = relay.rows(audit.DEST/"summary.csv")
        self.evidence = dict(method=s.sha(Path(__file__)),rules=s.sha(study.RULES),
                             tests=s.sha(audit.DEST/"receipt.json"),seed=SEED,key=KEY,records=records)
        self.end = self.run+(self.race.last+9)//10
        self.reveal = self.end+99
        self.total = self.reveal+332
        self.stills = [97,self.go+12,self.go+77,self.explain-40,self.explain+105,self.explain+184,
                       self.run+131,self.end-4,self.end+72,self.reveal+152]
        self.beats = [(0,"intro"),(self.go-31,"tick"),(self.go,"go"),(self.explain,"intro"),
                      (self.explain+133,"tick"),(self.run,"go"),(self.reveal,"end")]

    def frame(self,i):
        if i<self.go-56:
            return guide()
        if i<self.explain:
            return stationary(self.lanes,self.zoom,max(0,min(1500,10*(i-self.go))))
        if i<self.run:
            return switch(i-self.explain)
        if i<self.reveal:
            t = min(self.race.last,10*(i-self.run))
            notes = [(("PASS" if a.ok else "MISS")+"   /   STAND",MINT if a.ok else RED) for a in self.lanes]
            im = self.race.paint(t,notes)
            banner(im,t,"RACE")
            chip(im,"HURDLES    /    24 m    /    NO CONTACT",551,143,818,white,navy,28)
            s.c.audience(im,"Look for any difference between the first and third runners." if i<self.end else
                         "The first and third runners made exactly the same moves.")
            return im
        return score(self.results,i-self.reveal)


if __name__=="__main__":
    s.deliver(Film,"Recover standing ability while keeping a trained running policy")
