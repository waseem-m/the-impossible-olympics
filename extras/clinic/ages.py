"""One ancestry at three budgets. Replay 8 ms decisions and original 2 ms positions."""
import csv
from tempfile import TemporaryDirectory
from pathlib import Path

import cv2 as cv
import numpy as np

from track import biped
from clinic import history as h, stage as art, visitors as v
from clinic.stage import (text,title,slash,chip,curve,colors,badge,stat,
                          gold,white,navy,ICE,COLD,MINT,SHADOW,AA)

CHOICES = (960,1280,1792)
TAGS = ("Matched","Selected","Last")
TONES = (colors[1],colors[2],colors[0])
KEY = 424002
METHOD = h.HERE/"THREE_AGES.md"


def read():
    assert KEY==h.b.STARTS[48]
    entries = h.data(h.OUTPUT/"specialist.csv.gz")
    with (h.OUTPUT/"spring.csv").open() as f:
        curve_rows = list(csv.DictReader(f))
    assert tuple(int(r["check"]) for r in curve_rows)==h.EXTRA
    with TemporaryDirectory() as tmp:
        restored = h.restore(h.OUTPUT,Path(tmp))
        checks = h.specialist(entries,h.read(h.OUTPUT/"receipt.json")["actors"])
        h.same(h.OUTPUT/"spring.csv",checks)
        racers,tapes = [],[]
        for index,label,tone in zip(CHOICES,TAGS,TONES,strict=True):
            target, = [r for r in entries if (int(r["check"]),int(r["key"]))==(index,KEY)]
            info = dict(h.g.walk(),file=str(restored[str(index)]))
            row,(poses,_) = v.integrate(info,KEY)
            for field in ("success","stop","hit","fall","trace","actions","sweep","prefix"):
                assert str(row[field])==target[field]
            actual = h.v.native((info,12,"none",KEY))
            assert all(row[k]==actual[k] for k in ("success","stop","hit","trace","actions","sweep"))
            q = poses[:row["stop"]+1]
            assert h.v.digest(q)==row["trace"]
            racers.append(art.Run(label,row,q,tone))
            tapes.append(dict(update=index,**row))
    for row in curve_rows:
        block = [r for r in entries if r["check"]==row["check"]]
        assert [int(r["key"]) for r in block]==list(h.b.STARTS)
        assert sum(int(r["success"]) for r in block)==int(row["all144"])
    return art.Track(racers),tapes,curve_rows


class Film:
    name = "Three_Ages_of_Spring"

    def __init__(self):
        self.track,tapes,self.points = read()
        self.ages = {int(r["check"]):int(r["decisions"]) for r in self.points}
        self.scores = {int(r["check"]):int(r["all144"]) for r in self.points}
        assert self.ages[960]==h.h.MATCH and len(self.points)==16
        self.evidence = dict(case=KEY,tapes=tapes,scores=self.points,method=art.sha(METHOD),
                             data=art.sha(h.OUTPUT/"receipt.json"),fps=50)
        self.go = 279
        self.hold = self.go+(self.track.last+9)//10
        hits = [w.hit for w in self.track.runs if w.hit>=0]
        assert len(hits)==2 and max(hits)-min(hits)<100
        self.close = self.hold+96
        self.cut = min(hits)-120
        self.play = max(hits)+141-self.cut
        assert 0<self.cut and self.cut+self.play<min(w.stop for w in self.track.runs)
        # A fixed vertical crop must show both soles, including the highest flight.
        peak = max(w.body[self.cut:self.cut+self.play][:,[3,6],:,1].max() for w in self.track.runs)
        self.zoom = min(213.,np.floor(157./peak))
        for w in self.track.runs:
            soles = 177.-self.zoom*w.body[self.cut:self.cut+self.play][:,[3,6],:,1]
            assert np.all((soles>=17.)&(soles<=181.))
        self.stats = self.close+self.play+66
        self.history = self.stats+259
        self.total = self.history+391
        self.beats = [(0,"intro"),(self.go-75,"tick"),(self.go-50,"tick"),
                      (self.go-25,"tick"),(self.go,"go"),(self.hold,"end"),
                      (self.stats,"intro"),(self.history,"intro"),(self.history+181,"end")]
        self.beats.extend([(self.close,"intro"),(self.close+min(hits)-self.cut,"tick"),
                           (self.close+max(hits)-self.cut,"tick")])
        self.beats.sort()
        self.stills = [135,self.go-18,self.go+88,self.hold-29,self.hold+67,self.close+108,
                       self.close+141,self.close+self.play+20,self.stats+110,self.history+25,
                       self.history+112,self.total-51]

    def intro(self,i):
        im = art.dark()
        title(im,"THREE AGES OF SPRING","BIPED    /    ONE TRAINING HISTORY")
        badge(im,115,176,487,"THE EXTRA PRACTICE BET",gold)
        text(im,"Which Spring would you send to the final?",114,303,74,white,0.,"BlackItalic",1704)
        for j,(u,label,tone,note) in enumerate(zip(CHOICES,TAGS,TONES,(
                "Same action budget as one Academy career.",
                "The checkpoint chosen for the classroom.",
                "The very last update of the same run."),strict=True)):
            y = 476+j*153
            slash(im,113,y-44,339,86,tone,25)
            text(im,label,272,y,44,navy,.5,"BlackItalic",274)
            text(im,f"{self.ages[u]/1e6:.2f}M",514,y,48,white,face="BlackItalic")
            text(im,"actions",739,y,31,COLD)
            text(im,note,920,y,37,white,width=890)
            width = round(1260*self.ages[u]/self.ages[1792]*curve((i-8*j)/43))
            slash(im,514,y+45,1260,17,SHADOW,8)
            if width>8:
                slash(im,514,y+45,width,17,tone,8)
        art.c.audience(im,"One body, three checkpoints. Predict the most legal finishes in 144 starts.")
        return im

    def race(self,i):
        k = max(0,min(self.track.last,(i-self.go)*10))
        notes = [(f"{self.ages[u]/1e6:.2f} M ACTIONS",tone) for u,tone in zip(CHOICES,TONES,strict=True)]
        im = self.track.paint(k,notes)
        title(im,"THREE AGES OF SPRING",f"DEVELOPMENT    /    START {KEY}")
        slash(im,1518,0,462,109,navy,37)
        mode = "HOLD" if i>=self.hold else ("READY" if i<self.go else "1x")
        text(im,mode,1591,54,25,gold,.5,"BlackItalic",116)
        text(im,f"{k*.002:.3f} s",1871,54,42,white,1.,"BlackItalic",199)
        if i<self.go:
            chip(im,"GET READY      /      "+str(1+(self.go-i-1)//25),743,142,434,gold,navy,33)
        elif i>=self.hold:
            chip(im,self.track.ruling(),384,141,1152,gold,navy,34)
        else:
            chip(im,"THE SAME RESET   /   24 METRES   /   THREE CLEAN JUMPS",432,142,1056,white,navy,28)
        art.c.audience(im,"Touch a hurdle and this attempt is out, even if the runner reaches 24 metres."
                       if i<self.hold else "Both touches came at the final hurdle. Watch the feet in slow motion.")
        return im

    def closeup(self,i):
        # Fixed lens on the last bar. Each video frame advances one physics tick.
        k = self.cut+min(i,self.play-1)
        scale = self.zoom
        where,height = self.track.bars[-1]
        x = 971
        im = art.surface(scale,x-where*scale,3,True)
        title(im,"WHERE THE RACE TURNED","FINAL HURDLE    /    2 ms PER FRAME")
        slash(im,1518,0,462,109,navy,37)
        text(im,"HOLD" if i>=self.play else "1/10x",1591,54,25,gold,.5,"BlackItalic",116)
        text(im,f"{k*.002:.3f} s",1871,54,42,white,1.,"BlackItalic",199)
        chip(im,f"HURDLE THREE    /    {height*100:.0f} cm",689,144,586,white,navy,31)
        chip(im,f"{where:g} m",x-94,268,188,navy,gold,24)
        for j,w in enumerate(self.track.runs):
            top = 331+j*199
            lane = im[top:top+195]
            base = 177
            touched = 0<=w.hit<=k
            shade = art.RED if touched else gold
            art.draw_bar(lane,x,base,height,scale,"hit" if touched else None)
            p = (w.body[k]-[where,0])*[scale,-scale]+[x,base]
            biped(lane,p,w.color,scale)
            slash(im,-42,top+30,421,131,navy,24)
            text(im,w.title,32,top+68,36,w.color,face="BlackItalic")
            tag = f"Touch   {w.hit*.002:.3f} s" if touched else ("No contact" if i>=self.play else "No touch yet")
            text(im,tag,32,top+123,29,shade,width=272)
            if touched:
                t = k-w.hit
                cv.circle(lane,(x,base-round(height*scale)),28+round(10*curve(t/14)),shade,4,AA)
        art.c.audience(im,"Same clock in all lanes. Red marks the first recorded contact in each attempt.")
        return im

    def scoreboard(self,i):
        im = art.dark(True)
        title(im,"THE FULL FIELD","144 RESETS    /    RETROSPECTIVE")
        text(im,"Legal finishes",102,241,77,white,face="BlackItalic")
        text(im,"One specialist at three checkpoints",105,334,36,COLD)
        for j,(u,label,tone) in enumerate(zip(CHOICES,TAGS,TONES,strict=True)):
            y = 490+152*j
            text(im,label,113,y,52,tone,face="BlackItalic")
            text(im,f"{self.ages[u]/1e6:.2f}M",466,y,38,white)
            stat(im,self.scores[u],144,tone,i-10*j,728,y-15,818)
        art.c.audience(im,"These are repeated starts for one runner. The middle checkpoint was selected.")
        return im

    def history_graph(self,i):
        im = art.dark(True)
        title(im,"THE LAST TRAINING PHASE","16 CHECKPOINTS    /    144 RESETS EACH")
        text(im,"More practice did not guarantee a better hurdler.",99,216,65,white,0.,"BlackItalic",1717)
        text(im,"LEGAL FINISHES",95,319,26,COLD)
        x = lambda d:round(199+(d-8.5e6)*1600/7.5e6)
        y = lambda n:round(820-n*455/144)
        for n in (0,36,72,108,144):
            cv.line(im,(195,y(n)),(1815,y(n)),SHADOW,2,AA)
            text(im,str(n),166,y(n),29,ICE,1.)
        for j in range(9,17):
            text(im,str(j),x(j*1e6),862,29,ICE,.5)
        text(im,"TRAINING ACTIONS IN MILLIONS    /    ALL INHERITED PRACTICE INCLUDED",993,918,26,COLD,.5)
        last = None
        for j,(u,n) in enumerate(self.scores.items()):
            if i<j*12:
                break
            spot = x(self.ages[u]),y(n)
            if last is not None:
                cv.line(im,last,spot,white,6,AA)
            last = spot
        for j,(u,n) in enumerate(self.scores.items()):
            if i<j*12:
                break
            spot = x(self.ages[u]),y(n)
            special = u in CHOICES
            tone = TONES[CHOICES.index(u)] if special else white
            cv.circle(im,spot,15 if special else 8,navy,-1,AA)
            cv.circle(im,spot,10 if special else 5,tone,-1,AA)
            if special:
                xx,yy = spot
                label = f"{TAGS[CHOICES.index(u)]}    {n}"
                offset = (-121,-94,-182)[CHOICES.index(u)]
                dy = {960:237,1280:92,1792:-34}[u]
                if u==960:
                    cv.line(im,(xx,yy-18),(xx,yy-dy+44),tone,3,AA)
                chip(im,label,xx+offset,yy-dy,244,navy,tone,28)
        art.c.audience(im,"One history, one course and many chances to pick a checkpoint. Compare strategies across independent runs.")
        return im

    def frame(self,i):
        if i<self.go-75:
            return self.intro(i)
        if i<self.close:
            return self.race(i)
        if i<self.stats:
            return self.closeup(i-self.close)
        if i<self.history:
            return self.scoreboard(i-self.stats)
        return self.history_graph(i-self.history)


if __name__=="__main__":
    art.deliver(Film,"Spring at the Academy budget, the selected specialist and the last checkpoint.")
