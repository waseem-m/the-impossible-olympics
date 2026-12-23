"""Reconstruct the first paired rematch from actor means and audit its first colliding samples."""
from pathlib import Path
from math import ceil
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np

from academy.exam import RADII, centres
from geometry import distance
from teacher import rematch_scores as rs, relay as r
from clinic import stage as s
from clinic.stage import AA, COLD, MINT, RED, SHADOW, colors, gold, navy, white, text, chip, slash


ORDER = ("late-ppo","late-copy","late-ppd")
LABELS = ("Extra PPO","Copy","PPD")
TONES = (colors[0],colors[1],colors[2])
FOUR = ORDER+("late-anchor",)
KEY = rs.study.KEYS.start
SEED = rs.study.SEEDS[0]
TITLE = "THE COMEBACK"
RULE = Path(__file__).with_name("COMEBACK.md")


def approach(q, bars):
    axes = centres(q)
    gap = np.stack([distance(axes,RADII,x,h) for x,h in bars],axis=1)
    assert gap.shape==(len(q),len(bars),7)
    return gap


def play(course, actors, attempts):
    names = {m:f"{m}-{SEED}" for m in ORDER}
    runs,rows = [],[]
    for method,name,colour in zip(ORDER,LABELS,TONES,strict=True):
        ref, = [v for v in attempts if v["skill"]==course and v["method"]==method and
                int(v["key"])==KEY and v["rep"]==str(SEED)]
        row,(q,_,u) = r.race(KEY,course,lambda x:r.motor(actors[names[method]],x))
        # Use the grade writer's canonical representation for rounded floats and empty fields.
        with TemporaryDirectory() as tmp:
            output = Path(tmp)/"check.csv"
            rs.save(output,[row])
            actual, = r.rows(output)
            assert all(v==ref[k] for k,v in actual.items()), [(k,v,ref[k]) for k,v in actual.items() if v!=ref[k]]
        assert r.digest(q[:1])==ref["origin"] and r.digest(u)==ref["actions"]
        runs.append(s.Run(name,row,q,colour))
        rows.append(dict(method=method,**row))
    track = s.Track(runs,night=course=="tour")
    fail, = [i for i,v in enumerate(runs) if not v.ok]
    assert fail == (2 if course=="tour" else 0) and runs[fail].hit>0
    k = runs[fail].hit
    gaps = [approach(m.q,track.bars) for m in track.runs]
    bar,body = np.unravel_index(gaps[fail][k].argmin(),gaps[fail][k].shape)
    assert gaps[fail][:k].min()>=-1.e-9 and gaps[fail][k,bar,body]<-1.e-9
    assert all(gaps[i].min()>=-1.e-9 for i in range(3) if i!=fail)
    close = (fail,1)
    markers = dict(tick=k,bar=int(bar),part=int(body),position=track.bars[bar][0],
                   height=track.bars[bar][1],gaps=[float(gaps[j][k,bar].min()) for j in close])
    proof = dict(course=course,rows=rows,first_touch=markers)
    return dict(track=track,markers=markers,close=close,proof=proof,
                nearest=[gaps[j][:,bar,:].min(1) for j in close])


def render_header(im,t,mode,name=TITLE):
    s.title(im,name,f"SPRING   /   SEED {SEED}   /   START {KEY}")
    slash(im,1528,1,462,108,navy,35)
    text(im,mode,1593,54,25,gold,0.,"BlackItalic",95)
    text(im,f"{t*.002:.3f} s",1870,54,45,white,1.,"BlackItalic",206)


def opening():
    im = s.dark()
    s.title(im,TITLE,"DEVELOPMENT    /    ONE ATHLETE")
    text(im,"Can a champion coach itself?",108,239,76,white,face="BlackItalic",width=1700)
    text(im,"After a slump, Spring gets 32,768 more actions. An earlier version can help.",
         112,365,38,COLD,face="Bold",width=1700)
    for i,lesson in enumerate(("Keep learning from the race reward.",
                               "Ask a past self which move to make at each stride.",
                               "Combine the reward with advice from the former champion.")):
        y = 523+i*147
        slash(im,101,y-48,327,96,TONES[i],23)
        text(im,LABELS[i],264,y,39,navy,.5,"BlackItalic")
        text(im,lesson,493,y,38,white,face="Bold",width=1288)
    s.c.audience(im,"Take a vote. Who can finish both races without touching a hurdle?")
    return im


def totals(table,f):
    im = s.dark(True)
    s.title(im,TITLE,"ALL TESTS    /    8 PRACTICE SEEDS")
    text(im,"Can the old coach help across 768 races?",105,212,67,white,face="BlackItalic",width=1710)
    text(im,"Legal finishes on two tracks   /   PPO + KL uses a simpler penalty for straying from the teacher",
         107,327,34,COLD,face="Bold",width=1711)
    for j,(tag,name,col) in enumerate(zip(FOUR, LABELS+("PPO + KL",), TONES+(gold,), strict=True)):
        y = 468+j*119
        row, = [r0 for r0 in table if r0["method"]==tag and r0["course"]=="pooled"]
        wins,total = int(row["passes"]),int(row["n"])
        assert total==768
        text(im,name,114,y,39,col,0.,"BlackItalic")
        start = 443
        cv.rectangle(im,(start,y-21),(start+1026,y+22),SHADOW,-1)
        w = int(s.curve((f-j*7)/43)*1026*wins/total)
        if w>0:
            cv.rectangle(im,(start,y-21),(start+w,y+22),col,-1)
        text(im,f"{wins}   /   {total}",1794,y,42,white,1.,"BlackItalic")
    s.c.audience(im,"Copy and PPD both beat extra PPO for legal finishes in all eight practice seeds.")
    return im


def closeup(heat,t):
    tick = heat["markers"]["tick"]
    x,h = heat["markers"]["position"],heat["markers"]["height"]
    scale = 150.
    origin = 1133-x*scale
    im = s.surface(scale,origin,2,True)
    render_header(im,t,"1/10×" if t<tick else "HOLD","FIRST TOUCH")
    chip(im,"CLOSE REPLAY    /    SAME INSTANT    /    2 ms PER FRAME",391,142,1138,white,navy,28)
    chip(im,f"{h*100:.0f} cm",1060,268,146,white,navy,24)
    for i,(j,y) in enumerate(zip(heat["close"],(592,891),strict=True)):
        w = heat["track"].runs[j]
        gap = heat["nearest"][i][t]
        highlight = gap < -1.e-9
        s.draw_bar(im,1133,y,h,scale)
        s.c.render_body(im,(w.q,w.body),t,y,origin,scale,w.color)
        if highlight:
            cv.circle(im,(1133,round(y-scale*h/2)),61,RED,6,AA)
        slash(im,-30,y-216,370,192,navy,30)
        slash(im,-28,y-216,368,7,w.color,2)
        text(im,LABELS[j],34,y-169,37,w.color,0.,"BlackItalic",244)
        text(im,"NEAREST GAP",34,y-111,22,COLD,0.,"Black")
        label = "CONTACT" if highlight else f"{gap*100:.1f} cm"
        text(im,label,34,y-66,37,RED if highlight else white,0.,"BlackItalic",261)
        cx = w.x[t]*scale+origin
        assert 420<cx<1795
    s.c.audience(im,"One touch is enough for disqualification." if t==tick else
                 "Watch the shortest distance between the runner’s body and the obstacle.")
    return im


class Film:
    name = "The_Comeback"

    def __init__(self):
        data = rs.d.unroll(rs.DEST)
        for name,records in rs.tables(data,False).items():
            rs.s.same(rs.DEST/f"{name}.csv",records)
        actors = rs.load(rs.study.PUBLIC,False)
        self.casts = [play(task,actors,data) for task in ("race","tour")]
        self.report = r.rows(rs.DEST/"summary.csv")
        self.evidence = dict(program=s.sha(Path(__file__)),rules=s.sha(RULE),exam=s.sha(rs.DEST/"receipt.json"),
                             summary=s.sha(rs.DEST/"summary.csv"),actors=s.sha(rs.study.PUBLIC/"receipt.json"),
                             seed=SEED,start=KEY,records=[h["proof"] for h in self.casts])
        self.first = 308
        self.stills = [64]
        self.beats = [(0,"intro")]
        start = self.first
        for case in self.casts:
            track = case["track"]
            touch = case["markers"]["tick"]
            finish = start+ceil(track.last/10)
            rewind = finish+79
            end = rewind+165+94
            case.update(start=start,finish=finish,rewind=rewind,end=end)
            self.beats.extend([(start-41,"tick"),(start,"go"),(start+ceil(touch/10),3),
                               (rewind,"intro"),(rewind+165,3)])
            self.stills.extend([start+166,finish+21,rewind+97,rewind+187])
            start = end+87
            for t in range(touch-165,touch+1):
                for j in case["close"]:
                    x = track.runs[j].x[t]-case["markers"]["position"]
                    assert -4.7<x<4.4
        self.end = self.casts[-1]["end"]
        self.beats.append((self.end,"end"))
        self.total = self.end+332
        self.stills.append(self.end+182)

    def frame(self,i):
        if i<self.first-64:
            return opening()
        if i>=self.end:
            return totals(self.report,i-self.end)
        n = int(i>=self.casts[0]["end"])
        heat = self.casts[n]
        if i>=heat["rewind"]:
            t = heat["markers"]["tick"]-max(0,165-(i-heat["rewind"]))
            return closeup(heat,t)
        track = heat["track"]
        t = np.clip((i-heat["start"])*10,0,track.last)
        im = track.paint(t,list(zip(("RACE REWARD","FORMER SELF","BOTH"),TONES,strict=True)))
        render_header(im,t,"READY" if i<heat["start"] else "1×" if i<heat["finish"] else "HOLD")
        note = ("STANDARD HURDLES","FIRST TWO HURDLES MOVED   /   ALL THREE RAISED 3 cm")[n]
        message = ("Earn a legal finish before we compare times.","Same athletes and starting pose. Now the course is harder.")[n]
        if i>=heat["finish"]:
            note,message = track.ruling(),"One runner touched the bar. Let’s look more closely."
        chip(im,note,362,144,1197,gold if i>=heat["finish"] else white,navy,31)
        s.c.audience(im,message)
        return im


if __name__=="__main__":
    s.deliver(Film,"A single athlete races its own students")
