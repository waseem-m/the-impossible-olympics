"""A classroom backup. The same first key as the interactive player."""
import json
import sys
import cv2 as cv
import numpy as np
from arena_live.capture import BASE,KEYS,OUT,capture,places
from track import backdrop,BASES,layers
from movies_extra import encode
from lens_extra import (snapshot,athlete,colors,marque,chip,typefit as txt,white,navy,
                        slash,gold,COLD,MINT,ink,AA)

FIELD = ("Blitz","Stride","Spring")
GO,FINISH,REPLAY,END,TOTAL = 185,1185,1300,1600,1785


def lens(previous,distances):
    left,span = previous
    ahead,behind = max(distances),min(distances)
    ideal = max(40.,(ahead-behind+5)/.71)
    span = max(ideal*.97,span+.16*(ideal-span))
    target = min(behind-span*.18,max(-7.,ahead-span*.625))
    left = np.clip(left+.095*(target-left),ahead-span*.88,behind-span*.15)
    return left,span


class Field:
    def __init__(self):
        book = json.loads((BASE/"races.json").read_text())
        self.flight = []
        self.results = []
        for name in FIELD:
            tape = capture(("earth",name,KEYS[0]))
            e = tape.e
            stored, = (r for r in book["races"] if r["name"]==name and r["game"]=="earth"
                       and r["key"]==KEYS[0])
            assert all(stored[k]==v for k,v in tape.outcome.items()) and tape.valid
            self.results.append(tape.outcome)
            frames = [snapshot(e.model,e.view,e.ids,z,e.x0) for z in tape.q]
            self.flight.append((np.stack(frames),tape.distance,tape.dt))
        self.photo = places(self.results[1:])
        self.gold = places(self.results)
        self.lens = []
        cam = (-7.,40.)
        for i in range(1001):
            xs = [d[round(i/50/dt)] for p,d,dt in self.flight]
            cam = lens(cam,xs)
            for x in xs:
                assert .12<=((x-cam[0])/cam[1])<=.89
            self.lens.append(cam)
        self.delta = abs(self.results[1]["metres"]-self.results[2]["metres"])

    def frame(self,i):
        frame = np.empty((1080,1920,3),np.uint8)
        frame[:] = navy
        zoom = i>=REPLAY
        tick = min(1000,max(0,i-GO))
        sec = min(20.,18.5+(i-REPLAY)*.005) if zoom else tick/50
        group = (1,2) if zoom else (0,1,2)
        if not zoom:
            left,width = self.lens[tick]
            bases = BASES
        else:
            left,width = 64.0,14.5
            bases = (615,920)
        s = 1920/width
        if zoom:
            # Exactly the same 2 ms samples in the close-up. Two wider lanes.
            sec = round(sec*500)/500
        backdrop(frame,0,left+1100/s,s,sec,False)
        if zoom:
            frame[397:944] = cv.resize(layers(0)[2],(1920,547))
            frame[944:978] = navy
            cv.line(frame,(0,642),(1919,642),white,4,AA)
            for m in range(65,79):
                x = round((m-left)*s)
                cv.line(frame,(x,400),(x,934),ink("fb926e"),2,AA)
                txt(frame,f"{m} m",x,961,21,COLD,.5)
                for y in (636,931):
                    cv.line(frame,(x,y),(x,y-14),white,4,AA)
        frame[:117] = navy
        marque(frame,"PHOTO FINISH" if zoom else "EARTH DASH","INTERACTIVE ARENA",688)
        chip(frame,"BIPEDS   /   0.25x REPLAY" if zoom else "20 s    /    EXHIBITION",717,32,496,white,navy,25)
        chip(frame,"START   380001",1226,32,303,gold,navy,24)
        slash(frame,1550,0,412,108,navy,53)
        txt(frame,f"{sec:.3f} s" if zoom else f"{sec:.2f} s",1737,52,46,white,.5,"BlackItalic")
        if i<GO:
            note = "Can a high hurdler outsprint a sprinter? Pick Stride or Spring."
        elif i<FINISH:
            note = "Flat-track Stride or high hurdler Spring? Watch the gap."
        elif i<REPLAY:
            note = "Overall winner    /    "+" + ".join(self.gold)+"     •     Now watch the two bipeds."
        elif i<END:
            note = "The last 1.5 seconds, magnified. Both lanes have the same scale."
        else:
            note = " + ".join(self.photo)+f" leads the bipeds by {self.delta:.3f} m on this start."
        chip(frame,note,174,174,1572,gold,navy,32)
        for j,base in zip(group,bases):
            p,d,dt = self.flight[j]
            k = round(sec/dt)
            cx = (d[k]-left)*s
            pose = p[k]*[s,-s]+[-left*s,base]
            c = colors[j]
            athlete(frame,"cat" if j==0 else "walk",pose,c,s,base,cx,sec)
            if zoom:
                chip(frame,FIELD[j],1593,base-126,261,c,navy,33)
            else:
                x = round(np.clip(cx-129,15,1640))
                chip(frame,FIELD[j],x,base-151,258,c,navy,26)
        frame[978:] = navy
        for j,(p,d,dt) in enumerate(self.flight):
            x = 45+628*j
            c = COLD if zoom and j==0 else colors[j]
            txt(frame,FIELD[j],x,1028,42,c,face="BlackItalic")
            if not zoom or j>0:
                txt(frame,f"{d[round(sec/dt)]:.3f} m",x+545,1030,40,white,1.,"BlackItalic")
            else:
                txt(frame,"Overall race",x+545,1030,29,COLD,1.)
        return frame


if __name__=="__main__":
    show = Field()
    marks = [0,GO+420,FINISH,REPLAY+105,END,END+30]
    if "--preview" in sys.argv:
        frames = [cv.resize(show.frame(i),(560,315),interpolation=cv.INTER_AREA) for i in marks]
        cv.imwrite(str(OUT/"preview.jpg"),np.vstack([np.hstack(frames[i:i+2]) for i in range(0,6,2)]))
    else:
        encode("Beat_the_Sprinter",TOTAL,show.frame,[(0,"intro"),(GO,"go"),(FINISH,"end"),
               (REPLAY,"intro"),(END,"end")],destination=OUT/"movies",stills=marks,
               evidence=dict(runs=show.results,winner=show.gold,bipeds=show.photo,gap=show.delta))
