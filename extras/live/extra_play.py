"""Play the extra events on Linux. No training, video files or web server required."""
from dataclasses import replace
import argparse
from pathlib import Path
import json
import os
import time
import cv2 as cv

from display import Screen
from course_card import Editor
from extra_meet import (CARDS,LEVELS,CLASSROOM,LIVE_LENGTHS,Ticket,Race,manifest,replay)
from extra_screen import Field,SHORT
from lens_extra import typefit as txt,navy,white,COLD,gold,colors,slash,MINT
from practice import ROOT


HELP=(
    ("Space / Enter","Start, skip countdown, pause or resume"),
    ("Left / Right","Select one of eight events before or after a race"),
    ("N  /  S","Next start, or enter up to eight digits and press Enter"),
    ("[  /  ]","20, 40, 60, 80 or 100 seconds. Only 20 s was trained."),
    ("H  /  V","Hurdle height / test a single specialist in all three lanes"),
    ("C  /  X","Design seven heights / move bar 1 in 0.5 m steps (8–12 m)"),
    ("V again  /  B","Cycle height tests / choose which bar to change (1 to 7)"),
    ("Up / Down","Adjust the middle lane by 1 cm in the test, from 5 to 55 cm."),
    ("0  1  2  3","In biped running, choose Earth, Moon, ice or weak left drive"),
    ("A","Release a manual physics change and follow the schedule"),
    ("Z  /  T  /  .","Cycle the lens, quarter speed, or step 20 ms while paused"),
    ("J  /  K","Review the next or previous bar in the lens after a race"),
    ("R  /  D","Verify a finished replay, or finish after all bipeds have fallen"),
    ("F  /  Esc  /  Q","Fullscreen, return to start or quit"),
    ("?  /  /","Toggle this guide"),
)


class Studio:
    def __init__(self,ticket,recording=None,logdir=ROOT/"logs"/"live"):
        self.logdir=logdir
        self.quit=False
        self.help=False
        self.fullscreen=False
        self.phase="ready"
        self.match=None
        self.focus=2
        self.rate=1.
        self.buffer=None
        self.verified=False
        self.load(ticket,recording)

    def load(self,ticket,recording=None):
        if self.match is not None:
            self.match.close()
        self.ticket=ticket
        self.replaying=recording is not None
        self.match=replay(recording) if recording else Race(ticket)
        self.field=Field()
        self.phase="race" if recording else "ready"
        self.clock=0.
        self.buffer=None
        self.seconds_left=3.
        self.verified=bool(recording)
        self.review=None
        self.editor=None

    def finish(self):
        self.phase="results"
        record=self.match.record()
        if self.logdir is not None and not self.replaying:
            self.logdir.mkdir(exist_ok=True,parents=True)
            path=self.logdir/f"{self.ticket.event}-{self.ticket.key}-{time.time_ns()}.json"
            with path.open("x") as f:
                json.dump(record,f,indent=2,allow_nan=False)
            print("Recorded",path,flush=True)

    def advance(self,dt):
        if self.help or self.buffer is not None or self.editor is not None:
            return
        if self.phase=="count":
            self.seconds_left-=dt
            if self.seconds_left>0:
                return
            dt=-self.seconds_left
            self.phase="race"
        if self.phase=="race":
            self.clock=min(self.ticket.seconds,self.clock+dt*self.rate)
            if not self.replaying:
                self.match.advance(self.clock)
            if self.clock>=self.ticket.seconds:
                self.finish()

    def review_bar(self,increment):
        """Seek in a verified complete replay. Never advance a live athlete by hand."""
        if not self.ticket.bars or (self.phase!="results" and not self.replaying):
            return
        # Allow a runner that never reached the first bar to be selected.
        # A missing attempt must not send the viewer into a different lane.
        if self.focus is None:
            self.focus=2
        visits=self.match.attempts(self.focus)
        if not visits:
            self.review="No attempts for "+self.match.lanes[self.focus].name+"     Z   Choose a different runner"
            return
        prior=self.review
        if self.phase=="results":
            self.load(self.ticket,self.match.record())
            prior=None
        idx=(prior[0]+increment)%len(visits) if isinstance(prior,tuple) else (0 if increment>0 else len(visits)-1)
        when,n=visits[idx]
        self.review=(idx,n)
        self.clock=max(0.,when-.70)
        self.phase="race"
        self.rate=.25
        self.field=Field()

    def edit(self,pattern):
        if pattern is not None:
            self.editor=None
            if pattern:
                self.load(replace(self.ticket,lab=0,layout=pattern))

    def event(self,name):
        layout=self.ticket.layout if name in ("cat","walk") else ()
        first=self.ticket.first_x if name in ("cat","walk") else None
        self.load(replace(self.ticket,event=name,lab=0,layout=layout,first_x=first))

    def key(self,k):
        if k=="q":
            self.quit=True
            return
        if k=="f":
            self.fullscreen=True
            return
        if self.editor is not None:
            self.edit(self.editor.key(k))
            return
        if self.buffer is not None:
            if k=="escape":
                self.buffer=None
            elif k=="backspace":
                self.buffer=self.buffer[:-1]
            elif k.isdigit() and len(self.buffer)<8:
                self.buffer+=k
            elif k=="space":
                if self.buffer:
                    self.load(replace(self.ticket,key=int(self.buffer)))
                self.buffer=None
            return
        if k in ("/","?") or k=="escape" and self.help:
            self.help=not self.help
            return
        if self.help:
            return
        if k=="escape":
            if self.phase=="ready":
                self.quit=True
            else:
                self.load(self.ticket)
            return
        if k=="t":
            self.rate=.25 if self.rate==1 else 1.
        if k in ("j","k") and self.ticket.bars and (self.replaying or self.phase=="results"):
            self.review_bar(1 if k=="j" else -1)
            return
        if k=="z":
            self.review=None
            self.focus={None:0,0:1,1:2,2:None}[self.focus]
        if k=="space":
            if self.phase=="results":
                self.load(self.ticket)
            self.phase={"ready":"count","count":"race","race":"paused","paused":"race"}[self.phase]
            return
        if self.phase=="paused" and k==".":
            self.phase="race"
            self.advance(.02/self.rate)
            if self.phase=="race":
                self.phase="paused"
        if self.phase in ("race","paused"):
            if k=="d" and all(l.e.fallen for l in self.match.lanes) and not self.replaying:
                self.match.advance(self.ticket.seconds)
                self.clock=self.ticket.seconds
                self.finish()
            if not self.replaying and k in ("a","0","1","2","3"):
                self.match.switch(-1 if k=="a" else int(k))
            return
        if self.phase not in ("ready","results"):
            return
        if k=="r" and self.phase=="results":
            self.load(self.ticket,self.match.record())
        elif k in ("left","right"):
            event=CARDS[(CARDS.index(self.ticket.event)+(1 if k=="right" else -1))%len(CARDS)]
            self.event(event)
        elif k in ("[","]"):
            n=LIVE_LENGTHS.index(self.ticket.seconds)+(1 if k=="]" else -1)
            self.load(replace(self.ticket,seconds=LIVE_LENGTHS[n%len(LIVE_LENGTHS)]))
        elif k=="s":
            self.buffer=""
        elif k=="n":
            self.load(replace(self.ticket,key=(self.ticket.key+1)%100000000))
        elif k=="c" and self.ticket.bars:
            from running import course
            layout=self.ticket.layout or tuple(round(h*100) for _,h in
                   course(self.ticket.key,self.ticket.seconds,self.ticket.height)[:7])
            self.editor=Editor(layout)
        elif k in ("x","backspace") and self.ticket.bars:
            d=self.ticket.first_x
            new=None if k=="backspace" or d==12 else (8. if d is None else d+.5)
            self.load(replace(self.ticket,first_x=new))
        elif k=="h" and self.ticket.bars:
            change=0 if self.ticket.layout else 1
            self.load(replace(self.ticket,height=LEVELS[(LEVELS.index(self.ticket.height)+change)%len(LEVELS)],lab=0,layout=()))
        elif k=="v" and self.ticket.bars:
            self.load(replace(self.ticket,lab=(self.ticket.lab+1)%4))
        elif k=="b" and self.ticket.lab:
            self.load(replace(self.ticket,bar=self.ticket.bar%7+1))
        elif k in ("up","down") and self.ticket.lab:
            h=self.ticket.middle_cm+(1 if k=="up" else -1)
            self.load(replace(self.ticket,middle_cm=min(55,max(5,h))))

    def frame(self):
        tip=""
        if self.buffer is not None:
            tip="Start number     "+self.buffer+"▏       Enter to accept      Esc to cancel"
        if self.phase in ("race","paused") and self.replaying:
            tip="Verified replay     Space   Pause     T   Slow motion     Z   Lens     Esc   Return"
            if self.ticket.bars:
                tip="J / K   Review attempts     Z   Lens     Space   Pause     .   Step     T   Speed"
                if isinstance(self.review,tuple):
                    tip=f"Seek to bar {self.review[1]}    /    "+tip
        if isinstance(self.review,str) and not self.buffer:
            tip=self.review
        im=self.field.paint(self.match,self.phase,self.clock,focus=self.focus,lap=self.seconds_left,
                            sub=tip,speed=self.rate,replay=self.replaying)
        if self.editor is not None:
            self.editor.paint(im,self.ticket.seconds)
        elif self.help:
            cv.rectangle(im,(190,116),(1730,966),navy,-1)
            txt(im,"THE SPECIALISTS     /     LIVE CONTROLS",260,177,42,gold,face="BlackItalic")
            for i,(key,description) in enumerate(HELP):
                y=236+i*49
                txt(im,key,263,y,27,MINT)
                txt(im,description,570,y,26,white,face="Heavy",width=1065)
        elif self.phase=="ready":
            for i,event in enumerate(CARDS):
                x=306+i*166
                selected=event==self.ticket.event
                slash(im,x,338,168,49,gold if selected else navy,20)
                txt(im,SHORT[event],x+83,362,22,navy if selected else white,.5,face="BlackItalic")
        return im

    def click(self,x,y):
        if self.editor is not None:
            self.edit(self.editor.click(x,y))
            return
        if self.phase=="ready" and 338<=y<=387 and 306<=x<306+166*len(CARDS) and not self.help and self.buffer is None:
            self.event(CARDS[(x-306)//166])

    def close(self):
        self.match.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event",choices=CARDS,default="cat")
    parser.add_argument("--duration",type=int,choices=LIVE_LENGTHS,default=20)
    parser.add_argument("--seed",type=int,default=81001)
    parser.add_argument("--height",choices=LEVELS,default="high")
    parser.add_argument("--lab",type=int,choices=(0,1,2,3),default=0)
    parser.add_argument("--bar",type=int,choices=range(1,8),default=1,help="Hurdle to change in the height lab")
    parser.add_argument("--middle-cm",type=int,default=26,help="Middle sensor reading in height tests (5 to 55)")
    parser.add_argument("--first-m",type=float,choices=[8+i*.5 for i in range(9)],
                        help="Move only the first hurdle to the selected distance")
    parser.add_argument("--bars-cm",type=int,nargs=7,default=(),metavar="CM",
                        help="Seven custom hurdle heights, each 5 to 55 cm")
    parser.add_argument("--fullscreen",action="store_true")
    parser.add_argument("--replay",type=Path)
    parser.add_argument("--smoke",action="store_true",help="Finish and verify a heat using the SDL dummy driver")
    args=parser.parse_args()
    if args.smoke:
        os.environ["SDL_VIDEODRIVER"]="dummy"
    cv.setNumThreads(2)
    data=json.loads(args.replay.read_text()) if args.replay else None
    t=Ticket(**data["ticket"]) if data else Ticket(args.event,args.seed,args.duration,args.height,args.lab,args.middle_cm,args.bar,tuple(args.bars_cm),args.first_m)
    show=Studio(t,data,logdir=None if args.smoke else ROOT/"logs"/"live")
    screen=Screen(args.fullscreen)
    try:
        if args.smoke:
            screen.show(show.frame())
            if not data:
                show.key("space")
                show.advance(3.)
            for ratio in (.05,.25,.54,.85,1.):
                show.advance(t.seconds*ratio-show.clock)
                screen.show(show.frame())
            original=show.match.record()
            show.key("r")
            assert show.verified and show.match.record()==original
            print(t.event,t.seconds,"verified",[(r["athlete"],round(r["metres"],2)) for r in original["results"]])
            return
        screen.show(show.frame())
        last=time.monotonic()
        while not show.quit:
            now=time.monotonic()
            dt=min(.15,now-last)
            last=now
            redraw=show.phase in ("race","count") and not show.help
            show.advance(dt)
            for ev in screen.events():
                if ev[0]=="quit":
                    show.quit=True
                elif ev[0]=="key":
                    show.key(ev[1])
                    redraw=True
                elif ev[0]=="click":
                    show.click(*ev[1:])
                    redraw=True
                elif ev[0]=="blur" and show.phase=="race":
                    show.phase="paused"
                    redraw=True
            if show.fullscreen:
                screen.toggle()
                show.fullscreen=False
            if redraw:
                screen.show(show.frame())
            time.sleep(max(.001,.02-(time.monotonic()-now)))
    finally:
        show.close()
        screen.close()


if __name__=="__main__":
    main()
