"""A selected practice success at normal speed with an independent denominator."""
from argparse import ArgumentParser
from statistics import mean
import csv
import cv2 as cv
import numpy as np
from stairs import Film
from lens_extra import (navy,MINT,gold,white,COLD,typefit as text,AA,slash)
from movies_extra import encode,FPS
from extra_meet import Ticket
from practice import ROOT,OUT,sha


SELECTION=OUT/"selection"/"walk16"/"starts.csv"
SOURCE="reserve/again/1792"


def summary(file=SELECTION):
    with file.open() as f:
        rows=list(csv.DictReader(f))
    assert sorted(int(v["key"]) for v in rows)==list(range(92001,92049))
    assert all(v["source"]==SOURCE and v["level"]=="high" and v["task"]=="walk" for v in rows)
    return dict(n=len(rows),finished=sum(int(v["finish"]) for v in rows),
                perfect=sum(int(v["all_jumps"]) for v in rows),
                mean=mean(int(v["jumps"]) for v in rows),sha=sha(file))


class Highlight(Film):
    def __init__(self):
        super().__init__("walk","seven",SOURCE,ticket=Ticket("walk",key=90102,height="high"))
        assert self.result["finish"] and self.result["all_jumps"]
        self.head="SEVEN IN A ROW"
        self.tag="SELECTED RUN     /     90102"
        self.compare=summary()
        self.start=105
        self.ticks=[(round(i/FPS/self.dt),1) for i in range(20*FPS+1)]
        assert self.ticks[-1][0]==len(self.q)-1
        self.end=self.start+len(self.ticks)
        self.frames=self.end+428
        self.stills=[20,self.start,self.end-1,self.end+45,self.end+300]
        self.beats=[(0,"intro"),(self.start,"go"),(self.end,"end")]
        for b in self.bars:
            self.stills.append(self.start+round(b["cross"]*self.dt*FPS))
            self.beats.append((self.start+round(max(b["check"],b["passed"])*self.dt*FPS),1))
        self.stills.sort()
        self.beats.sort()

    def shot(self,f):
        if self.start<=f<self.end:
            return self.run(*self.ticks[f-self.start])
        kind="start" if f<self.start else "finish" if f<self.end+198 else "context"
        if kind not in self.cache:
            if kind=="start":
                im=self.run(0,1)
                slash(im,866,405,982,230,navy,66)
                text(im,"THE SEVEN-BAR CHALLENGE",1357,481,47,gold,.5,"BlackItalic",860)
                text(im,"Selected practice run    /    20 seconds    /    No cuts",1357,565,29,white,.5,"Heavy",832)
            elif kind=="finish":
                im=self.summary()
            else:
                im=self.heading(len(self.q)-1,"RESULT")[0]
                im[145:884,182:1738]=navy
                d=self.compare
                text(im,"HOW OFTEN DID IT HAPPEN?",960,240,58,gold,.5,"BlackItalic")
                text(im,"The same checkpoint on 48 other high courses",960,320,35,white,.5)
                for i,(v,t) in enumerate(((f'{d["perfect"]} / {d["n"]}',"All seven and finish"),
                                     (f'{d["finished"]} / {d["n"]}',"Reached 20 s"),
                                     (f'{d["mean"]:.2f}',"Mean jumps of 7"))):
                    xpos=498+467*i
                    text(im,v,xpos,492,67,MINT,.5,"BlackItalic",420)
                    text(im,t,xpos,579,32,white,.5,"Heavy",420)
                cv.line(im,(270,662),(1650,662),(107,74,36),2,AA)
                text(im,"A highlight chosen for its outcome. All comparison starts count.",960,737,31,COLD,.5,"Heavy",1360)
                text(im,"DEVELOPMENT    /    92001–92048    /    30–42 CM    /    RESERVE · AGAIN · 1792",960,808,25,gold,.5,"BlackItalic")
            self.cache[kind]=im
        return self.cache[kind]

    def make(self,preview):
        print(self.compare,self.result["jumps"],self.result["metres"],flush=True)
        if preview:
            data=[cv.resize(self.shot(i),(452,254),interpolation=cv.INTER_AREA) for i in self.stills]
            assert cv.imwrite(str(ROOT/"logs"/"preview-seven.jpg"),np.vstack(
                [np.hstack(data[i:i+3]) for i in range(0,len(data),3)]))
        else:
            encode(self.name,self.frames,self.shot,self.beats,stills=self.stills,evidence=dict(
                   ticket=vars(self.ticket),source=self.source,hash=self.lane.row["sha256"],
                   result=self.result,bars=self.bars,geometry=self.gaps,ticks=self.ticks,
                   first_frame=self.start,before_card=self.end,comparison=self.compare,
                   selected=True,mode="uncut practice highlight"))
        self.lane.close()


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--preview",action="store_true")
    Highlight().make(p.parse_args().preview)

