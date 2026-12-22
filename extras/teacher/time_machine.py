"""Spring races its past. All scoring, exchanges and the finish tape use native 2 ms samples."""
import numpy as np
import cv2 as cv

from track import biped
from teacher import finish as f,finish_scores as g,relay as r
from clinic import stage as a
from clinic.stage import (AA,COLD,ICE,MINT,RED,SHADOW,navy,colors,white,gold,
                          text,chip,slash,badge,curve)

EARLY,LATE,PUPIL = colors[1],colors[0],colors[2]
START = g.TEST.start
BASE = g.screen.PUBLIC/"finish"
EXAM = g.screen.PUBLIC/"finish-exam"
FIRST = ("early-250","late-250")
LAST = ("early","early-688","closing-head")
TITLES = ("Early first","Late first","Early","Handoff","Student")
TONES = (EARLY,LATE,EARLY,LATE,PUPIL)
H1,H2 = 1000,4*f.TICK


def prepare():
    g.audit(BASE,EXAM,False)
    pupils = f.recover(BASE)
    heat = {z["method"]:z for z in r.rows(EXAM/"exam.csv") if int(z["key"])==START and z["skill"]=="race"}
    runners = []
    tapes = {}
    proof = []
    for method,name,color in zip(FIRST+LAST,TITLES,TONES,strict=True):
        row,(q,x,u) = g.perform(pupils,method,"race",START)
        for k in ("status","trace","actions","stop","hit","first_fault","success"):
            assert str(row[k])==heat[method][k]
        tapes[method] = q,u
        proof.append(row)
        runners.append(a.Run(name,row,q,color))
    for method in LAST[1:]:
        q,u = tapes[method]
        np.testing.assert_array_equal(q[:H2+1],tapes["early"][0][:H2+1])
        np.testing.assert_array_equal(u[:f.TICK],tapes["early"][1][:f.TICK])
    assert all(w.ok for w in runners[2:]) and runners[0].hit!=-1 and runners[1].ok
    assert max(w.stop for w in runners[2:])-min(w.stop for w in runners[2:])<10
    report = [z for z in r.rows(EXAM/"summary.csv") if z["method"] in FIRST+LAST]
    return a.Track(runners[:2]),a.Track(runners[2:],night=True),proof,report


def heading(im,t,name,mode):
    a.title(im,name,f"DEVELOPMENT    /    SPRING    /    START {START}")
    slash(im,1528,1,460,108,navy,35)
    text(im,mode,1595,54,25,gold,0.,"BlackItalic",99)
    text(im,f"{t*.002:.3f} s",1870,54,45,white,1.,"BlackItalic",201)


def dial(im,k,cut,sec):
    end = 4075
    x = lambda n:492+round(min(n,end)/end*1335)
    text(im,"HANDOFF" if sec==1 else "CLOSING MOVE",54,976,23,COLD)
    text(im,f"{cut*.002:.3f} s",54,1031,47,white,face="BlackItalic")
    for j in (0,1):
        y = 963+53*j
        if sec==1:
            names,cols = (("Early","Late"),(EARLY,LATE)) if j==0 else (("Late","Early"),(LATE,EARLY))
        else:
            names,cols = (("Early","Late"),(EARLY,LATE)) if j==0 else (("Early","Learned output"),(EARLY,PUPIL))
        text(im,("Early first","Late first")[j] if sec==1 else ("Handoff","Student")[j],
             454,y+10,25,cols[-1] if sec==2 else cols[0],1.,"BlackItalic")
        for left,right,color,name in zip((0,cut),(cut,end),cols,names,strict=True):
            cv.rectangle(im,(x(left),y),(x(right),y+22),a.mix(navy,color,.42),-1)
            if k>left:
                cv.rectangle(im,(x(left),y),(x(min(k,right)),y+22),color,-1)
            text(im,name,(x(left)+x(right))//2,y+11,18,navy if k>(left+right)/2 else white,.5,"Black",144)
    cv.line(im,(x(cut),949),(x(cut),1049),gold,4,AA)
    for y in (956,1001,1048):
        cv.circle(im,(x(k),y),7,white,-1,AA)


def lesson(name,words,phrases,night,frame):
    im = a.dark(night)
    a.title(im,"THE TIME MACHINE",name)
    badge(im,114,180,490,"ONE ATHLETE   /   TWO AGES",gold)
    text(im,words,114,316,75,white,0.,"BlackItalic",1710)
    for i,(tag,value,col) in enumerate(phrases):
        y = 491+143*i
        progress = curve((frame-9*i)/25)
        slash(im,114,y-40,round(373*progress)+2,84,col,22)
        if progress>.92:
            text(im,tag,295,y,37,navy,.5,"BlackItalic",315)
        text(im,value,535,y,42,ICE,0.,"Black",1250)
    return im


def plot(report,methods,t,part):
    night = part==2
    im = a.dark(night)
    a.title(im,"THE TIME MACHINE","NEW STARTS    /    ONE CAREER")
    text(im,"Did the order matter?" if part==1 else "Can one policy beat its past?",
         104,202,64,white,face="BlackItalic")
    text(im,"Legal finishes on the same 24 starts per course",106,286,34,COLD)
    for title,col in (("STANDARD",759),("MOVED BARS    /    +3 cm",1390)):
        text(im,title,col,393,28,gold,.5,"BlackItalic",510)
    for i,m in enumerate(methods):
        y = 504+126*i
        j = (FIRST+LAST).index(m)
        text(im,TITLES[j],111,y,42,TONES[j],0.,"BlackItalic",335)
        for course,x in zip(r.TASKS,(490,1121),strict=True):
            row, = [v for v in report if v["task"]==course and v["method"]==m]
            assert int(row["n"])==24
            count = int(row["passes"])
            for b in range(24):
                tx = x+17*b
                state = b<round(count*curve((t-i*7)/48.))
                slash(im,tx,y-19,15,38,TONES[j] if state else SHADOW,4)
            text(im,f"{count}/24",x+546,y,33,white,1.,"BlackItalic",115)
    if part==1:
        text(im,"Next up    /    Let Early do the hard part. Who can bring it home?",105,824,37,ICE)
        a.c.audience(im,"Both orders use the same two policies and the same exchange time.")
    else:
        stats = {m:[s for s in report if s["method"]==m] for m in LAST[1:]}
        line = []
        for m,tag in zip(LAST[1:],("Handoff","Student"),strict=True):
            w,l = (sum(int(k[col]) for k in stats[m]) for col in ("wins","losses"))
            line.append(f"{tag}    {w} W   {l} L   {48-w-l} T")
        text(im,"Against Early across both courses",110,867,30,COLD)
        text(im,"     /     ".join(line),1770,867,30,white,1.,"BlackItalic",1100)
        a.c.audience(im,"A legal finish beats a failure. Two failures tie. Each pair shares a starting state.")
    return im


class Film:
    name = "The_Time_Machine"

    def __init__(self):
        one,two,proof,report = prepare()
        self.one,self.two,self.report = one,two,report
        self.evidence = dict(case=START,tapes=proof,summary=report,method=a.sha(r.HERE/"CAST.md"),
                             trained=a.sha(BASE/"receipt.json"),graded=a.sha(EXAM/"receipt.json"),
                             exchange=[H1,H2],fps=50)
        impact = one.runs[0].hit
        start,end = (impact//10)*10-205,(impact//10)*10+185
        self.first = [(k,"1x") for k in range(0,start-5,10)]
        self.first.extend((k,"1/5x") for k in range(start-5,end+5,2))
        self.first.extend((k,"1x") for k in range(end+5,one.last,10))
        self.first += [(one.last,"HOLD")]*94
        self.second = [(k,"1x") for k in range(0,two.last,10)]
        self.second += [(two.last,"HOLD")]*52
        # Replay one native physics tick per video frame, then freeze at the first finish.
        self.strip = list(range(min(z.stop for z in two.runs)-123,two.last+1))
        self.freeze = len(self.strip)
        self.strip.extend([min(z.stop for z in two.runs)]*158)
        self.go = 252
        self.half = self.go+len(self.first)
        self.card = self.half+247
        self.launch = self.card+260
        self.zoom = self.launch+len(self.second)
        self.end = self.zoom+len(self.strip)
        self.total = self.end+311
        self.beats = [(0,"intro"),(self.go-25,"tick"),(self.go,"go"),(self.go+100,"tick"),
                      (self.go+next(i for i,(k,_) in enumerate(self.first) if k>=impact),3),
                      (self.half,"end"),(self.card,"intro"),(self.launch,"go"),
                      (self.launch+(H2+9)//10,"tick"),(self.zoom,"intro"),(self.end,"end")]
        self.stills = [117,self.go+111,self.go+next(i for i,(k,_) in enumerate(self.first) if k>=impact),
                       self.half+97,self.card+144,self.launch+293,self.zoom+169,self.end+119]

    def frame(self,i):
        if i<self.go:
            im = lesson("ACT I    /    SWITCH AT 2.000 s","Would you trust your future self?",
                        [("Early","Spring at update 1,280 of its final phase.",EARLY),
                         ("Late","Same athlete after 2.1 million more actions.",LATE),
                         ("The catch","At two seconds, each uses the other's controls.",gold)],False,i)
            a.c.audience(im,"One body per lane. Only the policy changes. Which order will clear all three?")
            return im
        if i<self.half:
            t,speed = self.first[i-self.go]
            notes = [("LATE NOW",LATE),("EARLY NOW",EARLY)] if t>=H1 else [("EARLY",EARLY),("LATE",LATE)]
            im = self.one.paint(t,notes)
            heading(im,t,"SWITCH AT TWO",speed)
            if speed=="HOLD":
                message = self.one.ruling()
            elif speed=="1/5x":
                message = "Slow motion    /    Watch the last bar"
            elif t<H1:
                message = "Two policies. Opposite order."
            else:
                message = "Controls exchanged    /    The same body keeps moving"
            chip(im,message,348,145,1224,gold if t>=H1 else white,navy,32)
            dial(im,t,H1,1)
            return im
        if i<self.card:
            return plot(self.report,FIRST,i-self.half,1)
        if i<self.launch:
            im = lesson("ACT II    /    SWITCH AT 5.504 s","Can Spring learn its own finishing move?",
                        [("Early","Keep the earlier policy all the way.",EARLY),
                         ("Handoff","Bring Late in for the final stretch.",LATE),
                         ("Student","One policy with 390 extra weights learned from the handoff.",PUPIL)],True,i-self.card)
            a.c.audience(im,"All three start with exactly the same motion. Who takes the last stride?")
            return im
        if i<self.zoom:
            t,speed = self.second[i-self.launch]
            notes = [("EARLY",EARLY),("LATE NOW",LATE),("NEW OUTPUT",PUPIL)] if t>=H2 else [("EARLY",EARLY)]*3
            im = self.two.paint(t,notes)
            heading(im,t,"THE LAST STRIDE",speed)
            chip(im,"The closing move begins" if t>=H2 else "Identical motion until 5.504 s",
                 407,147,1106,gold if t>=H2 else white,navy,32)
            dial(im,t,H2,2)
            return im
        if i<self.end:
            return self.photo(self.strip[i-self.zoom],i-self.zoom>=self.freeze)
        return plot(self.report,LAST,i-self.end,2)

    def photo(self,k,frozen):
        # Fixed photo camera. The root marker is the actual horizontal coordinate used by the examiner.
        # Only the vertical crop follows each torso. Freeze every lane on the same first finish tick.
        scale,line = 236.,1150
        im = a.surface(scale,line-24*scale,3,True)
        for i,w in enumerate(self.two.runs):
            top = 331+i*199
            lane = im[top:top+196]
            stop = min(k,w.stop)
            q = w.q[stop]
            center = line+scale*(q[0]-24.)
            for cm in range(-300,301,25):
                gx = round(line+scale*cm/100.)
                cv.line(lane,(gx,0),(gx,14 if cm%50 else 26),ICE,3,AA)
                cv.line(lane,(gx,196),(gx,184 if cm%50 else 170),ICE,3,AA)
            pose = (w.body[stop]-q[:2])*[scale,-scale]+[center,97]
            biped(lane,pose,w.color,scale)
            # Semi-transparent timing gate over the sports artwork.
            cv.line(lane,(line,0),(line,196),navy,10,AA)
            cv.line(lane,(line,0),(line,196),white,4,AA)
            cv.circle(lane,(round(center),97),12,navy,-1,AA)
            cv.circle(lane,(round(center),97),6,MINT if k>=w.stop else gold,-1,AA)
            slash(im,-50,top+27,401,139,navy,18)
            text(im,w.title,35,top+67,33,w.color,face="BlackItalic")
            if k<w.stop:
                text(im,f"{(24.-q[0])*100:.1f} cm left",35,top+123,31,white,width=247)
            else:
                text(im,f"{w.stop*.002:.3f} s",35,top+121,42,MINT,face="BlackItalic")
        chip(im,"24 m",line-70,268,140,navy,gold,24)
        chip(im,"TORSO CLOSE-UP",49,268,307,white,navy,23)
        heading(im,k,"FINISH CAMERA","HOLD" if frozen else "1/10x")
        chip(im,"The dot marks the centre of the torso    /    One tick is 2 ms" if not frozen
             else "At the first finish    /    "+self.two.ruling(),
             320,141,1280,gold,navy,34)
        if frozen:
            for i,w in enumerate(self.two.runs):
                y = 430+199*i
                slash(im,1576,y-59,360,121,navy,20)
                text(im,"FINAL TIME",1733,y-28,21,COLD,.5,"Black")
                text(im,f"{w.stop*.002:.3f} s",1733,y+20,40,white,.5,"BlackItalic")
        x = lambda v:round(444+1388*(v-(self.two.last-26))/28.)
        text(im,"FINISH DELTAS",45,966,24,COLD)
        best = min(w.stop for w in self.two.runs)
        text(im,f"{(self.two.last-best)*2} ms spread" if frozen else "2 ms per tick",
             44,1028,39,white,face="BlackItalic")
        for m in range(self.two.last-26,self.two.last+3):
            cv.line(im,(x(m),977),(x(m),989 if m%5 else 1004),FAINT_COLOR,3,AA)
        for w in self.two.runs:
            if k<w.stop and not frozen:
                continue
            u = x(w.stop)
            cv.line(im,(u,953),(u,1039),w.color,5,AA)
            tx = u-12 if w.stop!=best else u-8
            text(im,w.title,tx,968,24,w.color,1.,"BlackItalic",110)
            word = "First" if w.stop==best else f"+{2*(w.stop-best)} ms"
            text(im,word,tx,1027,26,white,1.,"BlackItalic",104)
        if k>=self.two.last-26 and not frozen:
            cv.circle(im,(x(k),989),9,white,-1,AA)
        return im


FAINT_COLOR = a.FAINT

if __name__=="__main__":
    a.deliver(Film,__doc__)
