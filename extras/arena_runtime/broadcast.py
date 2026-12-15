"""Render live poses and immediate reviews using the same stadium and horizon."""
from math import ceil
from functools import lru_cache
import cv2 as cv
import numpy as np

from arena_runtime.lobby import Lobby
from arena_runtime.timeline import pace, contacts
from arena_runtime.graphics import (
    AA, white, gold, navy, colors, MINT, RED, COLD, STEEL, PANEL,
    LIGHT, INK, QUIET, fill, border, pill, logo, label, describe, draw_body,
)
from art27 import poly
from track import BASES, LANE
from arena_runtime.surface import scene, digits
from lens_extra import draw_bar


def finished(lane, ms):
    return lane.done and lane.ms <= ms and not lane.pool and lane.e.fallen


@lru_cache(12)
def header(title, key):
    strip = np.empty((113,1920,3),np.uint8)
    fill(strip,0,0,1920,113,navy)
    logo(strip,title,"THE IMPOSSIBLE OLYMPICS",631,111)
    label(strip,"START",996,32,19,QUIET)
    label(strip,f"{key:08d}",996,76,28,white)
    label(strip,"DEVELOPMENT EXHIBITION",1234,32,19,QUIET)
    return strip


def map_body(lane, ms, x, base, scale):
    dist, lateral = lane.position(ms)
    pose = lane.shape(ms)
    centre = base - LANE//2 + 20 if lane.pool else base
    return pose, dist, lateral, x, centre, scale


def show_course(im, layout, hits, left, base, scale, x_athlete, tags=True):
    for i, (pos, height) in enumerate(layout):
        x = round((pos-left)*scale)
        if not -25 <= x <= 1945:
            continue
        draw_bar(im, x, base, height, scale, "hit" if i in hits else None)
        if tags and scale >= 15 and 63 < x < 1857 and abs(x-x_athlete)>202:
            tag = "Hit" if i in hits else f"{round(height*100)}"
            pill(im,tag,x-33,base-70,66,32,navy,RED if i in hits else gold,19)


def impact(im,lane,ms,base,left,s):
    """Identify a recent physical bar contact, without moving the obstacle."""
    for j,t in lane.e.contacts:
        age = ms - (t+1)*lane.dt
        if 0 <= age < 500:
            x = round((lane.e.bars[j][0]-left)*s)
            if 340 < x < 1860:
                pill(im,"HIT",x-40,base-149,80,37,RED,navy,21)


def selected_view(im, lane, ms, i, view, pose, hits, layout):
    """Second view only. Keep the main race in the same shared coordinates."""
    body = lane.entry.body
    c = colors[i]
    frame = im[135:380,39:1881]
    frame[:] = PANEL
    t = ms/1000
    x,y = lane.position(ms)
    height = max(1.5,float(pose[:,:,1].max())+.24) if not lane.pool else 1.9
    s = min(137.,189./height)
    centre = 799
    base = 208
    if not lane.pool:
        frame[base:] = LIGHT
        cv.line(frame,(0,base),(1840,base),white,3,AA)
        for j in range(int(x)-9,int(x)+18):
            p = round(centre + (j-x)*s)
            cv.line(frame,(p,base+4),(p,base+17),QUIET,2,AA)
        show_course(frame,layout,hits,x-centre/s,base,s,centre,False)
    else:
        base = 118
        s = min(112.,100./max(.1,float(abs(pose[:,:,1]-y).max())))
        for j in range(int(x)-12,int(x)+20):
            p = round(centre+(j-x)*s)
            cv.line(frame,(p,5),(p,235),STEEL,2,AA)
    draw_body(frame,body,pose,x,y,centre,base,s,c,t,view.active.drive < 100)
    label(frame,f"LANE {i+1}     /     DETAIL",29,38,24,QUIET)
    label(frame,lane.entry.title,29,97,42,c,face="BlackItalic",width=476)
    label(frame,"Select the lane again to close",30,163,22,COLD,face="Bold")
    if lane.pool:
        title = "Lateral drift"
        stat = f"{y:+.2f} m"
    elif layout:
        title = "Solver contacts"
        stat = f"{len(hits)} bars"
    else:
        title = "Torso height"
        stat = f"{pose[0,:,1].mean():.2f} m"
    label(frame,title,1746,63,25,COLD,1.)
    label(frame,stat,1746,136,44,white,1.,"BlackItalic")
    border(im,39,135,1842,245,c,3)


class Stadium(Lobby):
    def draw(self, d):
        if d.screen in ("home","choose","startkey","sequence","grid","power","history","help","results","challenges"):
            getattr(self,d.screen)(d)
        elif d.screen in ("review","replay") and d.compare_lane is not None:
            self.duel(d)
        else:
            self.track(d)
        if d.error:
            self.message("Unable to run this race", d.error)
        return self.im

    def message(self, title, msg):
        self.regions = []
        im = self.im
        fill(im,254,408,1412,263,navy)
        border(im,254,408,1412,263,gold,3)
        label(im,title,960,490,45,gold,.5,"BlackItalic",1305)
        label(im,msg,960,580,31,white,.5,"Bold",1310)

    def track(self,d):
        im = self.begin()
        r,t,ms,s = d.race,d.ticket,d.ms,d.screen
        view = d.film.view(ms)
        sec = ms/1000
        left,span,world = view.left,view.span,view.active
        k = 4 if t.event=="mix" and world.world==2 else world.world
        scale = 1920/span
        scene(im,k,left,scale,sec,t.pool)
        layout = r.lanes[0].e.bars if t.hurdles else ()
        im[:113] = header(("CUSTOM  /  " if t.plan else "")+t.title.upper(), t.key)
        review = s in ("review","replay")
        status = {"replay":"REVIEW","review":"REVIEW  /  PAUSED","live":"LIVE","count":"READY",
                  "paused":"PAUSED","score":"AT THE BELL","confirm":"PAUSED"}[s]
        if d.speed < 1:
            status += "    ¼×"
        pill(im,status,625,28,315,56,RED if s=="live" else gold,INK,24)
        label(im,f"{t.seconds} s    /    {span:.0f} m view",1234,76,28,COLD)
        digits(im,f"{sec:.2f} s",1879,54,55,white,navy,1.)
        fill(im,0,112,1920,7,STEEL)
        fill(im,0,112,round(1920*ms/t.end),7,gold)
        start = round(-left*scale)
        if 286 < start <= 358:
            pill(im,"START",start-57,944,114,33,navy,gold,18)
        label(im,"CENTRE OF MASS" if t.pool else ("HEIGHT IN CM" if layout else "METRES"),
              28,960,19,MINT)
        view_label = ("Override" if view.manual else "Schedule")+"    /    "+describe(world,t.pool)
        if view.force:
            view_label += f"    /    {view.force:+d} N"
        pill(im,view_label,42,153,835,65,navy,MINT if view.manual else white,30)
        future = [(when,p) for when,p in r.plan if ms < when <= ms+2000]
        if not review and r.pending:
            pill(im,f"Queued for {r.pending[0]['effective']/1000:.2f} s",1157,153,718,65,gold,INK,30)
        elif future and not view.manual:
            when,v = future[0]
            tag = f"Next    {describe(v,t.pool,True)}    /    {(when-ms)/1000:.1f} s"
            pill(im,tag,1042,153,837,65,gold,INK,28)
        points = [a.position(ms)[0] for a in r.lanes]
        for i,lane in enumerate(r.lanes):
            base,c = BASES[i],colors[i]
            x = (points[i]-left)*scale
            over = finished(lane,ms)
            hits = contacts(lane,ms)
            if layout:
                show_course(im,layout,hits,left,base,scale,x)
            if d.focus == i or -2*scale < x < 1920+2*scale:
                params = map_body(lane,ms,x,base,scale)
                if d.focus == i:
                    selected_view(im,lane,ms,i,view,params[0],hits,layout)
                if -2*scale < x < 1920+2*scale:
                    draw_body(im,lane.entry.body,*params,c,sec,world.drive < 100)
            note = "Fall" if over else f"{pace(lane,ms):z.1f} m/s"
            if hits and not over:
                note = f"{len(hits)} hit"
            # A fixed lane strip avoids a label crossing a hurdle or the athlete.
            box = 17,base-152,255,119
            if self.region(box,"focus",i):
                border(im,*box,c,3)
            fill(im,*box,navy)
            fill(im,17,base-152,6,119,c)
            label(im,f"{i+1}   {lane.entry.title}",35,base-125,24,c,face="BlackItalic",width=222)
            digits(im,f"{points[i]:.2f} m",35,base-84,29)
            digits(im,note,35,base-50,20,RED if over or hits else COLD)
            if d.vote == i:
                label(im,"PICK",247,base-50,19,gold,1.)
            if x > 300:
                # The chevron is pinned to the actual distance at all zoom levels.
                poly(im,[(x-11,base-147),(x+11,base-147),(x,base-135)],navy)
                poly(im,[(x-9,base-146),(x+9,base-146),(x,base-137)],c)
            if layout:
                impact(im,lane,ms,base,left,scale)
        if d.focus is not None:
            self.region((39,135,1842,245),"focus", d.focus)
        if d.notice > 0 and s in ("live","paused"):
            self.note(d,265 if d.focus is None else 318)
        if s == "count":
            self.regions = []
            pill(im,f"{ceil(d.timer)}",842,176,236,155,navy,gold,119)
            label(im,"Space to pause",960,1028,28,COLD,.5)
        elif s == "score":
            self.message("Checking the finish","Verifying commands, substeps and jump legality…")
        elif s == "confirm":
            self.message("Leave this unfinished race?", "Incomplete races do not receive a result.")
            self.button("Continue",(566,684,372,80),"back",on=True)
            self.button("Leave race",(977,684,372,80),"discard",c=RED)
        elif review:
            self.review_buttons(d)
        else:
            self.live_buttons(d)

    def live_buttons(self,d):
        paused = d.screen=="paused"
        self.button("Resume" if paused else "Pause",(22,994,145,69),"pause",on=paused,size=23)
        self.button("1×" if d.speed!=1. else "¼×",(181,994,90,69),"speed",size=25)
        self.button("Step",(284,994,98,69),"step",1,disabled=not paused,size=22)
        step = 179 if not d.ticket.pool else 224
        for j,(title,item) in enumerate(d.cues):
            self.button(title,(403+j*step,994,step-10,69),"cue",item,c=MINT,size=23)
        self.button("Custom",(1311,994,153,69),"power",c=gold,size=23)
        self.button("Schedule",(1477,994,173,69),"cue",None,c=white,size=22)
        self.button("?",(1664,994,70,69),"help")
        self.button("Leave",(1747,994,149,69),"leave",c=RED,size=23)

    def review_buttons(self,d):
        paused = d.screen=="review"
        self.button("Play" if paused else "Pause",(26,994,178,69),"pause",on=paused)
        self.button("1×" if d.speed!=1. else "¼×",(218,994,102,69),"speed")
        self.button("‹",(341,994,92,69),"step",-1,size=37)
        self.button("›",(442,994,92,69),"step",1,size=37)
        fill(self.im,591,1022,978,13,LIGHT)
        x = 591+round(978*d.ms/d.review_end)
        fill(self.im,591,1022,x-591,13,gold)
        cv.circle(self.im,(x,1028),18,white,-1,AA)
        self.region((591,994,978,69),"seek")
        self.button("Results",(1623,994,267,69),"back")

    def duel(self,d):
        """A selected athlete at the same time in two independent integrations."""
        from arena_runtime.surface import ground, pool_background
        im = self.begin()
        pair, i, ms = d.pair, d.compare_lane, d.ms
        runs = (pair.crowd,pair.scheduled)
        lanes = [t.race.lanes[i] for t in runs]
        points = pair.positions(i,ms)
        poses = [lane.shape(ms) for lane in lanes]
        pool = d.ticket.pool
        span = max(22., (max(points)-min(points)+4.)/.60)
        if not pool:
            span = max(span, 1920*(max(p[:,:,1].max() for p in poses)+.30)/216)
        left = .5*(points[0]+points[1]) - .55*span
        s = 1920/span
        first, second = [run.view(min(ms,run.race.ms)) for run in runs]
        sec = ms/1000
        scene(im,first.active.world,left,s,sec,pool)
        fill(im,0,0,1920,119,navy)
        logo(im,"WITHOUT THE CROWD?",d.ticket.title.upper()+"   /   REVIEW",703,111)
        caption = {1.:"REVIEW",.5:"REVIEW    ½×",.25:"REVIEW    ¼×"}[d.speed]
        pill(im,"PAUSED" if d.screen=="review" else caption,
             742,30,255,57,gold,navy,25)
        label(im,"First change",1088,34,22,COLD)
        label(im,f"{pair.cues[0]/1000:.2f} s",1088,77,32,white)
        digits(im,f"{sec:.2f} s",1879,54,55,white,navy,1.)
        for j, name in enumerate(d.ticket.names):
            self.button(f"{j+1}    {name}",(40+j*436,145,423,62),"focus",j,
                        on=j==i,accent=colors[j],bg=navy,size=24)
        self.button("First cue",(1370,145,239,62),"jump",0,bg=navy)
        self.button("Last cue",(1620,145,254,62),"jump",-1,bg=navy,disabled=len(pair.cues)==1)
        gap = points[0]-points[1]
        msg = ("Same initial pose, controller and scheduled physics" if ms <= pair.cues[0]
               else f"Crowd minus schedule    /    {gap:+.3f} m")
        pill(im,msg,40,242,1281,69,navy,white,32)
        pill(im,f"Start    {d.ticket.key:08d}",1372,242,504,69,navy,gold,28)
        for j,(lane,pose,view,c) in enumerate(zip(lanes,poses,(first,second),(gold,MINT),strict=True)):
            top = 341+j*276
            base = top+242
            track = im[top:top+276]
            if pool:
                track[:] = pool_background()[:276]
            else:
                # Reuse the original surface period in the common comparison camera.
                ground(track,view.active.world,left,s)
                show_course(im,lane.e.bars,contacts(lane,ms),left,base,s,(points[j]-left)*s)
            fill(im,0,top,1920,4,white)
            x = (points[j]-left)*s
            draw_body(im,lane.entry.body,pose,points[j],lane.position(ms)[1],x,
                      top+137 if pool else base,s,c,sec,view.active.drive<100)
            if not pool:
                impact(im,lane,ms,base-78,left,s)
            fill(im,24,top+31,339,211,navy)
            fill(im,24,top+31,6,211,c)
            label(im,"Crowd race" if j==0 else "Schedule alone",48,top+70,31,c,face="BlackItalic")
            label(im,describe(view.active,pool,True),48,top+121,23,white,width=292)
            end = ms>=lane.ms
            status = ("Fall" if finished(lane,ms) else
                      "Legal" if end and lane.result()["legal"] else "Incomplete" if end
                      else f"{pace(lane,ms):z.1f} m/s")
            digits(im,f"{points[j]:.2f} m",48,top+169,33)
            if view.force:
                status = f"{view.force:+d} N    /    " + status
            label(im,status,48,top+215,21,COLD)
        fill(im,0,892,1920,86,navy)
        fill(im,0,892,1920,4,white)
        label(im,"Same start    •    Same controller    •    Only audience changes removed",
              42,935,25,COLD,width=1230)
        label(im,f"Common scale    /    {span:.1f} m",1876,936,25,white,1.)
        self.review_buttons(d)
