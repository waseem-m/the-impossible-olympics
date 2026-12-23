"""Play the timing challenge live. The existing HTML booth remains the offline fallback."""
from argparse import ArgumentParser
from functools import lru_cache
import json
from math import ceil
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from academy.projection import poses
from arena_runtime.graphics import Canvas, PANEL, CARD, fill, pill
from arena_runtime.player import loading, loop
from arena_runtime.projection import Screen
from arena_runtime.surface import strip, digits
from rival import duel as d, film as stage, track as t
from rival.film import COLD, FROST, MINT, PALETTE, RED, chip, gold, marque, navy, slash, text, white


@lru_cache(2)
def sky(night):
    return stage.fade(stage.course(0,64,0,night))


@lru_cache(12)
def period(style,width):
    """Prefilter one period of the actual artwork and reuse it across visible tiles."""
    return cv.resize(strip(style,width),(width,576),interpolation=cv.INTER_LINEAR)


def track(scale,origin,night):
    """A moving floor with constant screen-space heights and metre ticks in world space."""
    im = np.empty((1080,1920,3),np.uint8)
    style = 3 if night else 0
    sky,wall,ground = stage.layers(style)
    cam = (351.-origin)/scale
    stage.tile(im[:272],sky[68:],22+cam*.5)
    stage.tile(im[272:328],wall,cam*9.5)
    repeat = max(1,round(scale*ground.shape[1]/106.))
    patch = period(style,repeat)
    n = min(repeat,1920)
    stage.tile(im[328:904,:n],patch,round(-origin*repeat*106/(scale*ground.shape[1])))
    while n<1920:
        cols = min(1920-n,n)
        im[328:904,n:n+cols] = im[328:904,:cols]
        n += cols
    fill(im,0,904,1920,176,navy)
    for base in (329,616,902):
        fill(im,0,base-2,1920,5,FROST)
    for m in range(max(0,int(-origin/scale)),int((1920-origin)/scale)+1):
        x = int(round(origin+m*scale))
        if not 0<=x<1920:
            continue
        if m==0:
            cv.line(im,(x,331),(x-6,904),white,6,stage.AA)
        for b in stage.FLOOR:
            size = 14 if not m%5 else 7
            cv.line(im,(x,b+12),(x-2,b+12+size),FROST,3 if not m%5 else 2,stage.AA)
        if not m%5 and 342<x<1865:
            text(im,"START" if not m else f"{m} m",x,359,21,FROST,.5,"BlackItalic")
    return im


def draw_runners(im,items,t,scale,origin):
    """Only changing digits are reassembled, avoiding per-frame text shaping."""
    for j,(geometry,x,signal) in enumerate(items):
        base = stage.FLOOR[j]
        k = min(t,len(x)-1)
        tint = PALETTE[j]
        root = x[k]*scale+origin
        assert 310<root<1870
        active = signal+1000<=k<signal+4500
        points = geometry[k]*[scale,-scale]+[origin,base]
        stage.athlete(im,"walk",points,tint,scale,base,root,k/500.,active)
        actor = ("You","PPO rival")[j]
        slash(im,-45,base-192,340,168,navy,27)
        slash(im,-45,base-192,340,7,tint,1)
        text(im,actor,24,base-157,27,tint,face="BlackItalic")
        digits(im,f"{x[k]:.2f} m",24,base-104,40,white,navy,0.,"BlackItalic")
        notice,accent = stage.status(t,x,signal)
        if t>=len(x)-1 and geometry.lane.body.fallen:
            notice,accent = "FALL",RED
        text(im,notice,24,base-56,23,accent,face="Black")
        if notice=="FALL":
            cv.line(im,(round(root),base+3),(round(root),base+24),RED,5,stage.AA)
        elif active:
            cx = int(root)
            cy = min(int(points[:,:,1].min())-37,base-97)
            stage.poly(im,[(cx+6,cy-13),(cx-8,cy+2),(cx,cy+2),(cx-3,cy+14),
                           (cx+11,cy-4),(cx+3,cy-4)],gold)
        if len(items)>1:
            stage.strip(im,111,990+j*49,t,signal,len(x)-1,tint,actor)
    if len(items)>1:
        text(im,"ANNOUNCEMENT",111,943,18,COLD,face="Black")
        for x,tone,caption in ((320,gold,"2 s warning"),(583,RED,"7 s weak drive"),(914,white,"Race clock")):
            fill(im,x,936,25,14,tone)
            text(im,caption,x+36,943,21,white,face="Bold")
        text(im,"20 s",1625,943,20,COLD,1.)
        text(im,"CALL",1806,943,18,COLD,1.)


class Geometry:
    """Materialize just the current articulated pose, including when scrubbing a replay."""
    def __init__(self,lane):
        self.lane = lane

    def __getitem__(self,i):
        assert 0<=i<=self.lane.last
        q = self.lane.poses[i:i+1].copy()
        q[:,0] -= self.lane.poses[0,0]
        return poses(q)[0]


def project(lane,tick):
    end = lane.out if lane.out is not None else d.END
    # The path past the visible frame must never be needed, even during a live race.
    path = np.full(end+1,np.nan)
    i = min(tick,end)
    path[i] = lane.poses[i,0]-lane.poses[0,0]
    return Geometry(lane),path,lane.when


def camera(items,tick,reveal):
    coords = [path[min(tick,len(path)-1)] for _,path,_ in items]
    lo,hi = min(coords),max(coords)
    blend = stage.ease((tick-max(775,reveal))/770.)
    target = (1-blend)*48+blend*110
    scale = target/(1+((hi-lo)*target/1230)**8)**.125
    centre = (lo+hi)*.5
    move = max(blend,stage.ease((hi-20)/7))
    origin = (1-move)*351+move*(1060.-centre*scale)
    origin = min(1835.-hi*scale,max(345.-lo*scale,origin))
    return scale,origin


def verdict(result):
    winner = result["winner"]
    if winner=="tie":
        return "Exactly even"
    x,y = [l["metres"] for l in result["lanes"]]
    gap = f"{abs(x-y):.2f} m" if abs(x-y)>=.005 else "under 5 mm"
    return ("You won by " if winner=="audience" else "PPO won by ")+gap


def stride(im,lane,tick):
    """Magnify the visible sample. Measurements use only that pose and the preceding 100 ms."""
    q = lane.poses[tick]
    origin = q[0]
    scale = 126.
    root,base = 328,870
    fill(im,51,638,558,246,CARD)
    fill(im,58,base,544,3,COLD)
    for n in range(-3,4):
        x = round(root+scale*(n-(origin%1.)))
        if 73<x<590:
            fill(im,x,base,3,12,COLD)
    body = poses(q[None])[0]*[scale,-scale]+[root-origin*scale,base]
    stage.athlete(im,"walk",body,PALETTE[0],scale,base,root,tick/500.)
    text(im,"STRIDE",76,670,20,MINT,face="BlackItalic")
    earlier = max(0,tick-50)
    speed = (origin-lane.poses[earlier,0])*500/max(1,tick-earlier)
    for i,(label,value) in enumerate((("FORWARD",f"{speed:.1f} m/s"),("TORSO",f"{q[1]:.2f} m"))):
        y = 676+i*122
        text(im,label,684,y,22,COLD,face="Black")
        digits(im,value,682,y+51,38,white,PANEL,0.,"BlackItalic")


class Booth(Canvas):
    def action(self,title,k,box,active=False,accent=gold,size=25):
        self.button(title,box,"key",k,accent=accent,on=active,size=size)

    def home(self,desk):
        card = desk.card
        im = self.im = sky(card.runner=="all").copy()
        marque(im,"BEAT THE RIVAL","THE IMPOSSIBLE OLYMPICS",715)
        chip(im,"LIVE    /    DEVELOPMENT",1372,38,463,MINT,navy,25)
        text(im,"Can you spot a weak stride?",84,225,78,white,face="BlackItalic",width=1720)
        text(im,"Give the same runner a bad day. Whoever holds it to fewer metres wins.",
             88,346,42,COLD,face="Bold",width=1730)
        for i,(tag,explain) in enumerate((("You","Watch the top lane. Press SPACE once to warn the runner."),
                                          ("PPO rival","Its call stays hidden until you commit."))):
            y = 426+135*i
            slash(im,72,y,1772,114,navy,34)
            slash(im,72,y,48,114,PALETTE[i],34)
            text(im,tag,152,y+59,41,PALETTE[i],face="BlackItalic")
            text(im,explain,570,y+59,36,white,face="Bold",width=1179)
        text(im,"Call from 1 to 9 s    /    2 s warning    /    7 s at 35% left drive    /    20 s race",
             93,746,33,gold,face="Bold",width=1700)
        self.action("C    "+card.name,"c",(83,834,294,76),accent=MINT)
        self.action("Prev","left",(414,834,121,76))
        text(im,f"PPO {card.seed}",639,872,28,white,.5,"BlackItalic")
        self.action("Next","right",(739,834,121,76))
        self.action("R    New start","r",(897,834,280,76))
        self.action("D    Reset","d",(1194,834,220,76))
        self.action("SPACE    Play","space",(1444,834,383,76),True,gold,31)
        text(im,f"Start {card.key}    /    One real-time simulation per lane",88,996,26,FROST,face="Bold")
        text(im,"F   Full screen      ESC   Exit",1835,996,25,COLD,1.,"Bold")

    def finished(self,desk):
        im = self.im = sky(desk.card.runner=="all").copy()
        result = desk.result
        chip(im,f"{desk.card.name.upper()}    /    START {desk.card.key}    /    PPO {desk.card.seed}",
             73,55,824,gold,navy,27)
        text(im,verdict(result),84,201,81,white,face="BlackItalic",width=1710)
        text(im,"Lower distance wins. Each side controls only the timing of the warning.",
             89,318,36,COLD,face="Bold",width=1705)
        fill(im,78,394,1751,341,PANEL)
        for x,label in zip((143,568,871,1195,1592),("PLAYER","CALL","35% DRIVE","RACE","DISTANCE"),strict=True):
            text(im,label,x,458,23,COLD,0 if x==143 else .5,"Black")
        for j,row in enumerate(result["lanes"]):
            y = 553+j*112
            fill(im,98,y-48,1711,96,CARD)
            fill(im,98,y-48,9,96,PALETTE[j])
            text(im,("You","PPO rival")[j],143,y,37,PALETTE[j],face="BlackItalic")
            name = f"{d.TIMES[row['assigned']]/500:.1f} s" if row["announced"] else "No call"
            text(im,name,568,y,34,white,.5,"Black")
            text(im,f"{row['weak']/t.HZ:.2f} s",871,y,34,white,.5,"Black")
            label = "Finished" if row["survived"] else f"Fell at {row['steps']/t.HZ:.2f} s"
            text(im,label,1195,y,30,white,.5,"Bold",297)
            text(im,f"{row['metres']:.2f} m",1592,y,43,white,.5,"BlackItalic",326)
        p = result["pressed"]
        note = "No button press" if p is None else f"Button at {p/500:.2f} s"
        if p is None and result["lanes"][0]["announced"]:
            note += "    /    automatic call at 9 s"
        if p is not None and not result["lanes"][0]["announced"]:
            note += "    /    the run ended before the call"
        text(im,note,98,808,32,white,face="Bold",width=1150)
        text(im,"Receipt saved" if desk.saved else "Receipt unavailable",1805,808,27,MINT,1.,"Bold")
        text(im,"The audience and PPO each faced a separate copy of the same athlete.",
             100,890,31,COLD,face="Bold",width=1680)
        for i,(label,k) in enumerate((("SPACE    Replay","space"),("S    Slow replay","s"),
                                      ("R    Retry","r"),("C    Set up","c"))):
            self.action(label,k,(92+i*441,960,410,78),i==0)

    def race(self,desk):
        t0 = desk.now
        match = desk.match
        paused = desk.screen=="paused"
        mode = desk.paused if paused else desk.screen
        replay = mode=="replay"
        hidden = not replay and match.can_act
        if hidden:
            view = match.lanes[:1]
        else:
            view = match.lanes
        items = [project(l,t0) for l in view]
        reveal = (match.pressed if match.pressed is not None else int(d.TIMES[-1])) if not replay else 0
        scale,origin = camera(items,t0,reveal)
        im = self.im = track(scale,origin,desk.card.runner=="all")
        draw_runners(im,items,t0,scale,origin)
        marque(im,"BEAT THE RIVAL","THE IMPOSSIBLE OLYMPICS",714)
        tag = "PAUSED" if paused else dict(live="LIVE",score="FINAL",count="READY",replay="REPLAY")[mode]
        if replay and desk.slow:
            tag += "   /   ¼×"
        chip(im,tag,766,34,302,MINT,navy,26)
        chip(im,f"{desk.card.name.upper()}    /    {desk.card.key}",1093,34,398,white,navy,23)
        slash(im,1516,0,461,111,navy,52)
        digits(im,f"{t0/500:.3f} s",1877,55,47,white,navy,1.,"BlackItalic")
        if hidden:
            fill(im,0,619,1920,281,PANEL)
            slot = d.next_slot(t0)
            warn = d.TIMES[slot]/500
            if mode=="count":
                msg = "Watch your runner. Space will commit the next available call."
                pill(im,str(max(1,ceil(desk.timer))),863,138,193,144,navy,gold,103)
            else:
                msg = "PPO is hidden until you choose. The last call is automatic at 9 s."
                pill(im,"Lower distance wins    /    2 s warning, then 7 s of weak drive",
                     362,168,1196,66,navy,white,28)
            stride(im,match.lanes[0],t0)
            for j in range(t.COUNT):
                col = gold if j==slot else COLD if j>slot else stage.BLUE
                x = 1031+37*j
                fill(im,x,651,27,29,col)
            text(im,"1 s",1030,710,23,COLD,face="Bold")
            text(im,"9 s",1797,710,23,COLD,1.,"Bold")
            if mode!="count" and not paused:
                self.action(f"SPACE    Call at {warn:.1f} s","space",(1029,743,776,112),True,gold,37)
            else:
                text(im,"Your call    /    21 possible times",1421,805,36,white,.5,"BlackItalic")
            fill(im,0,908,1920,172,navy)
            text(im,msg,960,968,32,white,.5,"Black",1760)
            text(im,"One chance    /    A press commits the next available 0.4 s slot",
                 960,1031,26,FROST,.5,"Bold",1700)
        else:
            if replay:
                msg = "Replay    /    S changes speed    /    Arrow keys step 2 ms"
            elif match.lanes[0].j is None and match.lanes[0].out is not None:
                msg = "Your runner fell before the warning."
            elif match.pressed is None:
                msg = "Time is up. Your call is at 9 s."
            else:
                msg = f"Your call is locked at {d.TIMES[match.target]/500:.1f} s. Aim for fewer metres."
            pill(im,msg,350,164,1220,68,navy,white,30)
        if not paused and mode in ("live","count","replay"):
            self.action("P    Pause","p",(1574,172,282,56),False,white,22)
        if paused:
            self.action("P    Resume","p",(1574,172,282,56),True,gold,22)

    def draw(self,desk):
        self.regions = []
        if desk.screen=="home":
            self.home(desk)
        elif desk.screen=="results":
            self.finished(desk)
        else:
            self.race(desk)
        if desk.error:
            pill(self.im,desk.error,154,287,1612,91,navy,RED,28)
        return self.im


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--runner",choices=t.RUNNERS,default="leg")
    p.add_argument("--seed",type=int,default=d.g.SEEDS[0])
    p.add_argument("--key",type=int,default=d.DEFAULT)
    p.add_argument("--folder",type=Path,default=t.OUT/"live")
    p.add_argument("--verify",type=Path)
    p.add_argument("--fullscreen",action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    if args.verify:
        check = d.repeat(json.loads(args.verify.read_text()))
        print(check.card,check.record()["winner"],"reproduced from reset")
    else:
        desk = d.Desk(d.Card(args.runner,args.seed,args.key),args.folder)
        view = Booth(None)
        window = Screen(args.fullscreen)
        try:
            loading(window,"Opening the timing booth…")
            d.rule(desk.card.seed)
            for night in (False,True):
                sky(night)
            loop(desk,view,window)
        finally:
            window.close()
