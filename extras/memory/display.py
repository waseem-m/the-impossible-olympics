"""Shared stadium and scoreboard for standing, recovery, running and the real final."""
from functools import lru_cache
from math import ceil

import cv2 as cv
import numpy as np

from academy.cinema import stadium
from academy.exam import centres
from academy.match_art import Field
from arena_runtime.graphics import (fill, label, logo, pill, draw_body, CARD, COLD, MINT, RED, QUIET,
                                    PANEL, colors, gold, white, navy)
from arena_runtime.surface import digits
from memory.recall import TESTS, LESSONS

PROMPTS = (
    "Who still remembers how to stop?",
    "Can a good listener also run?",
    "Who can recover from a surprise?",
    "Does keeping an old skill help win a new race?",
)
RULES = (
    "Finish quiet and upright within 60 cm of the mark. The last 0.4 s count.",
    "Run at least 16 m and stay upright for all eight seconds.",
    "An 80 ms push at the torso. Same standing test, with no warning.",
    "24 m in 12 s. Clear all three solid bars in flight and land without falling.",
)
DETAIL = {
    "plain":"Sequential PPO", "coach":"Earlier self as teacher", "recent":"Current policy as teacher",
    "late":"Late balance class", "review":"Mixed refresher lessons", "direct":"Full races only",
    "progressive":"Raise the bars in stages",
}
BASES = (548, 737, 926)


@lru_cache(1)
def background():
    im = stadium(3)
    logo(im, "MEMORY COACH", "THE OLYMPIC ACADEMY", 709, 115)
    return im


def ruling(lane):
    row = lane.result
    if row["fall"] >= 0:
        return "Fall"
    if row["skill"] == "run":
        return "Pass" if row["success"] else "Short of 16 m"
    if lane.body.static:
        tail = lane.poses[-201:]
        if np.max(abs(tail[:,0])) >= .6:
            return "Left the zone"
        if np.max(abs(tail[:,2])) >= .45:
            return "Too much tilt"
        if not row["success"]:
            return "Still moving"
        return "Pass"
    return row["status"].title()


def camera(lanes, tick, moving):
    traces = [lane.poses[:tick+1,0] for lane in lanes]
    lo = min(-1.15 if moving else -6., *(q.min()-1. for q in traces))
    hi = max(18. if moving else 6., *(q.max()+1. for q in traces))
    scale = min(89., 1435./(hi-lo))
    return scale, round(1098 - .5*(lo+hi)*scale)


def field(im, lanes, tick, names, task, popup=True):
    moving = task=="run"
    scale, start = camera(lanes,tick,moving)
    if moving:
        goal = start + round(16*scale)
        fill(im, goal-3, 370, 6, 576, gold)
        pill(im, "16 m", goal-68, 313, 136, 55, navy, gold, 27)
    else:
        half = round(.6*scale)
        area = im[370:945,start-half:start+half]
        cv.addWeighted(area,.54,np.full_like(area,MINT),.46,0,area)
        for x in (start-half, start+half):
            fill(im, x-2, 370, 4, 576, white)
        pill(im, "STAY HERE", start-117, 315, 234, 52, navy, MINT, 25)
    for y in range(375,940,19):
        fill(im,start-1,y,3,10,white)
    first = lanes[0].body
    push = task=="recover" and first.push_t*4 <= tick < (first.push_t+10)*4
    for i,(lane,b,tint) in enumerate(zip(lanes,BASES,colors,strict=True)):
        k = min(tick,lane.integrated)
        q = lane.poses[k]
        end = lane.result is not None and k>=lane.stop
        x = round(start+q[0]*scale)
        fill(im,24,b-143,285,130,navy)
        fill(im,24,b-143,6,130,tint)
        label(im,names[i],52,b-112,32,tint,0,"BlackItalic",222)
        digits(im,f"{q[0]:z.2f} m",53,b-75,27)
        verdict = ruling(lane) if end else ("Push" if push else ("Running" if moving else "Balancing"))
        color = (MINT if lane.result["success"] else gold) if end else COLD
        label(im,verdict,54,b-39,21,color,0,"Black",231)
        draw_body(im,"walk",centres(q[None])[0,:,::-1,:],q[0],0.,x,b,scale,tint,k*.002)
        if push and not end:
            sign = 1 if lane.body.force>0 else -1
            y = round(b-q[1]*scale)
            cv.arrowedLine(im,(x-127*sign,y),(x-20*sign,y),RED,11,cv.LINE_AA,tipLength=.31)
    if not popup:
        return
    message = RULES[TESTS.index(task)]
    if task=="recover" and first.push_t*4 <= tick < first.push_t*4 + 365:
        direction = "RIGHT" if first.force > 0 else "LEFT"
        message = f"{'PUSH' if push else 'AFTER PUSH'}    /    {abs(first.force):.0f} N   {direction}    /    80 ms"
    elif not moving and tick >= 1300:
        message = "SCORING WINDOW    /    Last 0.4 s"
    pill(im,message,311,185,1298,68,navy,gold if push or tick>=1300 and not moving else white,29)


class Board(Field):
    def menu(self, d):
        a = d.card
        im = self.begin(0)
        logo(im, "MEMORY COACH", "THE OLYMPIC ACADEMY", 817, 145)
        pill(im, "DEVELOPMENT    /    LIVE TEST", 1412, 46, 452, 63, navy, MINT, 23)
        fill(im,56,221,1808,720,PANEL)
        fill(im,56,221,8,720,gold)
        j = TESTS.index(a.task)
        label(im,PROMPTS[j],110,291,53,white,0,"BlackItalic",1668)
        label(im,RULES[j],110,359,28,COLD,0,"Bold",1668)
        for i,(task,name) in enumerate(zip(TESTS,LESSONS)):
            self.action(name,task,(110+i*425,409,404,69),i==j,gold,27)
        for i, arm in enumerate(a.arms):
            x = 110+i*566
            self.action(f"{i+1}    {a.field[i]}",str(i+1),(x,518,545,77),True,colors[i],31)
            label(im,DETAIL[arm],x+272,629,23,white,.5,"Bold",490)
        label(im,"TRAINING SEED",112,705,22,QUIET)
        self.action("Prev","left",(110,734,118,67))
        label(im,str(a.seed),306,767,31,white,.5)
        self.action("Next","right",(386,734,118,67))
        label(im,f"TRAINING    /    {a.unit*98304:,} DECISIONS",553,705,22,QUIET)
        self.action(f"U    Unit {a.unit} of 128","u",(551,734,448,67))
        label(im,f"SAME START    /    {a.key}",1045,705,22,QUIET)
        self.action("R    Random","r",(1044,734,211,67))
        self.action("D    Default","d",(1268,734,211,67))
        self.action("Q    Lineup","q",(1494,734,292,67),False,MINT)
        label(im,"C    Next test      /      1, 2, 3    Change athlete",110,869,26,COLD,0,"Bold",972)
        self.action("SPACE      Begin test","space",(1141,828,647,84),True,gold,32)
        label(im,"One body per lane    /    125 decisions per second    /    Same starting pose",67,1004,24,COLD)
        label(im,"F   Full screen       ESC   Exit",1858,1004,23,QUIET,1)

    def track(self,d):
        if d.card.task=="race":
            return super().track(d)
        a = d.card
        self.regions = []
        self.im = im = background().copy()
        paused = d.screen=="paused"
        state = d.paused if paused else d.screen
        info = ("PAUSED" if paused else {"count":"READY","score":"CHECKING",
                "live":"LIVE","replay":"REPLAY"}[state]) + ("   /   0.25×" if d.slow else "")
        pill(im,info,759,27,340,62,navy,MINT,27)
        pill(im,f"{a.seed}    /    UNIT {a.unit}",1127,27,352,62,navy,white,25)
        digits(im,f"{d.ms/1000:.3f} s",1850,57,50,white,navy,1)
        field(im,d.heat.lanes,d.tick_id,a.field,a.task,popup=state!="count")
        if state=="count":
            pill(im,str(max(1,ceil(d.timer))),842,138,236,154,navy,gold,112)
        self.action("SPACE    " + ("Resume" if paused else "Pause"),"space",(35,978,301,74))
        self.action("S    " + ("Normal" if d.slow else "Slow motion"),"s",(352,978,326,74))
        if state=="replay":
            self.action("Left   /   −2 ms","left",(723,978,305,74))
            self.action("Right   /   +2 ms","right",(1045,978,305,74))
        else:
            label(im,a.title,1110,1015,29,white,.5)
        self.action("ESC    Set up","escape",(1558,978,327,74))

    def board(self,d):
        if d.card.task=="race":
            return super().board(d)
        a = d.card
        im = self.banner(d)
        fill(im,55,234,1810,692,PANEL)
        count = sum(l.result["success"] for l in d.heat.lanes)
        label(im,f"{count} of 3 passed",112,315,58,gold,0,"BlackItalic",1010)
        info = f"{a.seed}    /    Unit {a.unit}    /    Start {a.key}"
        label(im,info,1800,316,26,COLD,1)
        for x,k in zip((147,760,1113,1534),("STRATEGY","FINAL POSITION","STOP","RULING")):
            label(im,k,x,411,22,QUIET,0 if x==147 else .5)
        for i,lane in enumerate(d.heat.lanes):
            y = 489+101*i
            fill(im,106,y-41,1707,84,CARD)
            fill(im,106,y-41,6,84,colors[i])
            label(im,a.field[i],147,y,34,colors[i],0,"BlackItalic",362)
            r = lane.result
            label(im,f"{r['metres']:z.2f} m",760,y,30,white,.5)
            label(im,f"{r['stop']*.002:.3f} s",1113,y,29,white,.5)
            label(im,ruling(lane),1534,y,30,MINT if r["success"] else gold,.5)
        label(im,RULES[TESTS.index(a.task)],111,806,27,white,0,"Bold",1649)
        label(im,"Receipt saved   /   Verify every decision" if d.saved else "Unsaved result",111,871,22,COLD)
        for text,key,x,w in (("SPACE   Replay","space",55,350),("S   Slow replay","s",422,322),
                             ("R   Run again","r",762,306),("C   Next test","c",1085,349),
                             ("ESC   Set up","escape",1451,414)):
            self.action(text,key,(x,960,w,77),key=="space",gold)
