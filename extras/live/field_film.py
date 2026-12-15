"""Complete 20 s events. Every score is checked against the independent evaluator."""
import argparse
import json
from pathlib import Path
import cv2 as cv
import numpy as np

from extra_meet import Race,Ticket,entrant,plain,replay,CARDS
from extra_screen import Field
from measure import trial,spec
from movies_extra import encode,DEST,FPS
from practice import ROOT,save

INTRO=150
COUNT=150
MAIN=20*FPS
PODIUM=225
TOTAL=INTRO+COUNT+MAIN+PODIUM
STILLS=(0,204,462,579,702,907,1138,1298,1380)
POOL=[("Point","Root reward","Root"),("Centre","Body reward","COM"),
      ("Surge","Body + lane cost","swim2/lane2/640")]


def verify_race(ticket,rows=None):
    race=Race(ticket,rows)
    race.advance(ticket.seconds)
    record=race.record()
    for i,l in enumerate(race.lanes):
        file,cfg=spec(ticket.task,l.row["source"])
        row,b=trial(file,cfg,ticket.key,ticket.event,ticket.height,ticket.seconds,override=ticket.options(i))
        assert row["digest"]==l.info["digest"]
        assert all(l.info[k]==v for k,v in row.items()),(row,l.info)
        assert plain(b)==l.detail
    return race,record


def race_signals(race):
    beats=[(0,"intro"),(INTRO,"tick"),(INTRO+50,"tick"),(INTRO+100,"tick"),(INTRO+COUNT,"go"),
           (INTRO+COUNT+MAIN,"end")]
    for step,w in race.timeline[1:]:
        beats.append((INTRO+COUNT+round(step*race.dt*FPS),w))
    return sorted(beats)


def part(i):
    if i<INTRO:
        return 0.,"ready",0.
    if i<INTRO+COUNT:
        return 0.,"count",(INTRO+COUNT-i)/FPS
    if i<INTRO+COUNT+MAIN:
        return (i-INTRO-COUNT)/FPS,"race",0.
    return 20.,"results",0.


def shoot(event,preview=False,rows=None):
    t=Ticket(event=event)
    match,record=verify_race(t,rows)
    f=Field()
    p=ROOT/"logs"
    name="race-"+event
    frames={}
    def shot(i):
        time,phase,lap=part(i)
        if phase!="race" and (phase,round(lap+.4999)) in frames:
            return frames[phase,round(lap+.4999)]
        im=f.paint(match,phase,time,film=True,lap=lap)
        if phase!="race":
            frames[phase,round(lap+.4999)]=im
        return im
    if preview:
        samples=[cv.resize(shot(i),(576,324),interpolation=cv.INTER_AREA) for i in STILLS]
        page=np.vstack([np.hstack(samples[i:i+3]) for i in (0,3,6)])
        cv.imwrite(str(p/f"preview-{event}.jpg"),page,[cv.IMWRITE_JPEG_QUALITY,94])
    else:
        encode(name,TOTAL,shot,race_signals(match),stills=STILLS,evidence=record)
    match.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("events",nargs="+",choices=CARDS)
    p.add_argument("--preview",action="store_true")
    p.add_argument("--pool-alone",action="store_true",help="Render the selected swimmer before other athletes are exported")
    a=p.parse_args()
    for event in a.events:
        if a.pool_alone:
            assert event=="pool"
        shoot(event,a.preview,[entrant(n,d,"pool",path) for n,d,path in POOL] if a.pool_alone else None)
