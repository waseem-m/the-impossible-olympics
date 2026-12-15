"""Watch one uncut approach sequence on the classroom editor's seven-bar preset."""
import argparse
from bisect import bisect_left
from pathlib import Path
import cv2 as cv
import numpy as np

from course_card import Editor,STAIRS
from extra_meet import Ticket,Lane,plain,entrant,manifest
from lens_extra import (athlete,draw_bar,marque,board,stamp,chip,point,colors,
                        typefit as txt,AA,white,gold,navy,COLD,RED,MINT,NIGHT,slash,turf)
from measure import spec,trial
from movies_extra import encode,FPS
from geometry import audit
from practice import ROOT


def frame_schedule(length,dt,bars):
    # Integer indices in the integrated trajectory. Every change of speed
    # aligns with the same 20 ms display grid. No trajectory interpolation.
    count=round((length-1)*dt*FPS)
    centres=[]
    for b in bars:
        encounter=[k for k in (b["cross"],b["hit"]) if k>=0]
        if encounter:
            centres.append(min(encounter)*dt)
    def slow(t):
        return any(abs(t-a)<=.46 for a in centres)
    result=[]
    for frame in range(count):
        parts=4 if slow(frame/FPS) else 1
        for j in range(parts):
            index=min(length-1,round((frame+j/parts)/(dt*FPS)))
            result.append((index,parts))
    result.append((length-1,1))
    assert result[0][0]==0
    assert all(a<=b for (a,_),(b,_) in zip(result,result[1:]))
    return result


def status(b,i):
    if 0<=b["hit"]<=i:
        return "Contact",RED
    if b["jump"] and max(b["check"],b["passed"])<=i:
        return "Jump",MINT
    if 0<=b["passed"]<=i:
        return "Passed",white
    if 0<=b["cross"]<=i:
        return "In play",gold
    return "",COLD


class Film:
    def __init__(self,task,name,source=None,*,ticket=None):
        ticket=self.ticket=ticket or Ticket(task,key=81001,layout=STAIRS)
        assert task==ticket.event
        self.head="THE STAIRCASE"
        self.tag="DEV     /     81001"
        if source is None:
            roster=manifest()
            selected=roster["runners"][roster["lab"][task]]
            source=selected["source"]
        else:
            selected=entrant("Practice","Development",task,source)
        lane=self.lane=Lane(ticket,selected,1)
        while not lane.done:
            lane.sample(0)
        self.q=q=np.array(lane.q)
        self.dt=lane.dt
        self.x=q[:,0]-lane.x0
        self.pose=np.array([lane.pose(j) for j in range(len(q))])
        self.gap=(self.pose[:,:,:,1].min(axis=-1)-lane.e.radii).min(axis=1)
        r,detail=trial(*spec(task,source),ticket.key,ticket.event,ticket.height,override=ticket.options(1))
        assert lane.info["digest"]==r["digest"] and plain(detail)==lane.detail
        self.cm=tuple(round(100*b["height"]) for b in detail)
        if ticket.layout:
            assert self.cm==ticket.layout
        self.result=r
        self.task=task
        self.source=source
        self.name=name
        self.bars=detail
        self.kind="Cat" if lane.cat else "Biped"
        self.gaps=plain(audit(name,task,self.q,detail))
        self.ticks=frame_schedule(len(q),lane.dt,detail)
        self.start=140
        self.end=self.start+len(self.ticks)
        self.frames=self.end+235
        self.stills=[10,self.start,self.end-1,self.end+100]
        self.beats=[(0,"intro"),(self.start,"go"),(self.end,"end")]
        indices=[i for i,_ in self.ticks]
        for b in self.bars:
            event=b["hit"] if b["hit"]>=0 else b["cross"]
            if event>=0:
                f=self.start+bisect_left(indices,event)
                self.stills.append(f)
                self.beats.append((f,3 if b["hit"]>=0 else 1))
        self.stills=sorted(set(self.stills))
        self.beats.sort()
        self.intro=Editor(STAIRS)
        self.cache={}

    def heading(self,j,tag):
        s=244 if self.lane.cat else 241
        base=823
        pos=self.x[j]
        # Smooth the camera, never the measured poses. Use a centred 240 ms
        # boxcar with a little look-ahead. Keep a common, fixed metres scale.
        rad=round(.12/self.dt)
        centre=self.x[max(0,j-rad):j+rad+1].mean()
        origin=646-centre*s
        image=turf(0,origin%s+2*s,s,base)
        marque(image,self.head+"     /     "+self.kind.upper())
        stamp(image,j*self.dt,tag)
        chip(image,self.tag,946,26,430,white)
        return image,origin,s,base

    def run(self,i,parts):
        j=i
        im,x0,s,base=self.heading(j,"¼ SPEED" if parts==4 else "REAL TIME")
        x=self.x[i]
        # A moving scale. The camera follows, the ticks and labels do not.
        for m in range(max(0,int(x)-4),int(x)+7):
            u=round(x0+s*m)
            if 40<=u<=1880 and all(abs(b["x"]-m)>.5 for b in self.bars):
                txt(im,f"{m} m",u,895,21,white,.5,"Black")
        root=x0+x*s
        relevant=None
        for n,b in enumerate(self.bars):
            r=x0+s*b["x"]
            if not -100<r<2020:
                continue
            if -1.75<b["x"]-x<=3.6:
                relevant=n
            state,_=status(b,j)
            draw_bar(im,r,base,b["height"],s,"hit" if state=="Contact" else "clear" if state=="Jump" else None)
            if 96<r<1824:
                chip(im,f"{self.cm[n]} cm",round(r)-75,851,150,gold if state!="Contact" else RED,navy,25)
        # Past torso positions. Nothing predicts the future landing.
        for k in range(max(0,i-round(.42/self.dt)),i,max(1,round(.036/self.dt))):
            pos=point((x0+s*self.x[k],base-s*self.pose[k,0,:,1].mean()))
            cv.circle(im,pos,5,navy,-1,AA)
            cv.circle(im,pos,3,white,-1,AA)
        p=self.pose[i]*[s,-s]+[x0,base]
        athlete(im,self.task,p,colors[1],s,base,root,j*self.dt)
        n_ok=0
        last=None
        for n,b in enumerate(self.bars):
            state,col=status(b,j)
            if state=="Jump":
                n_ok+=1
                last=b
            x1=102+n*246
            active=n==relevant
            slash(im,x1,165,244,114,navy,26)
            if active:
                cv.line(im,(x1+20,277),(x1+216,277),gold,5,AA)
            txt(im,f"{n+1}    /    {self.cm[n]} cm",x1+122,198,24,gold if active else white,.5,"BlackItalic")
            label=f"{b['gap']*100:.1f} cm gap" if state=="Jump" else state or ("Approach" if active else "Waiting")
            txt(im,label,x1+122,243,25,col,.5,"Black",184)
        board(im,f"{self.x[i]:.2f} m","FROM START",70)
        board(im,f"{max(0,self.gap[i])*100:.1f} cm","FLOOR GAP NOW",522)
        value=f"{last['flight']:.2f} s" if last is not None else "—"
        board(im,value,"LAST VERIFIED FLIGHT",978,MINT)
        board(im,f"{n_ok} / 7","VERIFIED JUMPS",1445,gold)
        return im

    def summary(self):
        r=self.result
        i=len(self.q)-1
        im,*_=self.heading(i,"FINISH" if r["finish"] else "FELL")
        im[154:876,194:1726]=navy
        txt(im,"ONE POLICY     /     SEVEN HURDLES",270,217,39,gold,face="BlackItalic")
        txt(im,f"{r['metres']:.2f} m",1640,217,40,white,1,"BlackItalic")
        columns=[273,498,798,1104,1418]
        for x,z in zip(columns,("BAR","HEIGHT","PEAK GAP","FLIGHT","RULING")):
            txt(im,z,x,302,23,COLD)
        for a,b in enumerate(self.bars):
            y=369+a*65
            passed=b["jump"]
            state,col=status(b,i)
            if state!="Contact" and not passed:
                state="No jump" if max(b["passed"],b["cross"])>=0 else "Unreached"
                col=COLD
            cells=[f"{a+1}    /    {b['x']:.0f} m",f"{100*b['height']:.0f} cm",
                   f"{b['gap']*100:.1f} cm" if passed else "—",
                   f"{b['flight']:.2f} s" if passed else "—",state]
            for x,z in zip(columns,cells):
                txt(im,z,x,y,31,col if x==columns[-1] else white,face="Heavy")
        txt(im,"Peak gap is measured below the lowest body part during a verified flight.",270,825,25,COLD,face="Heavy")
        board(im,self.kind,"RUNNER",70)
        board(im,f"{self.result['jumps']} / 7","VERIFIED JUMPS",516,MINT)
        board(im,str(r["hits"]),"BARS HIT",956,RED if r["hits"] else MINT)
        board(im,"20 s" if r["finish"] else f"{r['seconds']:.2f} s","FINISHED" if r["finish"] else "FALL AT",1428)
        return im

    def shot(self,f):
        if self.start<=f<self.end:
            return self.run(*self.ticks[f-self.start])
        before=f<self.start
        if before not in self.cache:
            if before:
                im=self.heading(0,"REPLAY")[0]
                self.intro.paint(im,20)
                im[135:959,181:1754]=navy
                txt(im,"THE STAIRCASE",960,214,70,gold,.5,"BlackItalic")
                txt(im,"One "+self.kind.lower()+". Seven solid hurdles. Will a lower bar get a smaller jump?",
                    960,306,34,white,.5,"Heavy")
                cv.line(im,(272,723),(1651,723),white,3)
                for i,h in enumerate(STAIRS):
                    x=372+i*196
                    draw_bar(im,x,723,h/100,670)
                    txt(im,f"{h} cm",x,783,36,white,.5,"BlackItalic")
                txt(im,"Fixed start 81001    /    Four times slower at the bars    /    No resets",
                    960,889,30,COLD,.5,"Heavy")
            else:
                im=self.summary()
            self.cache[before]=im
        return self.cache[before]

    def render(self,preview=False):
        print(self.name,self.source,self.result["seconds"],self.result["jumps"],
            [round(b["gap"]*100) if b["jump"] else "-" for b in self.bars],flush=True)
        if preview:
            frames=[cv.resize(self.shot(k),(512,288),interpolation=cv.INTER_AREA) for k in self.stills]
            while len(frames)%3:
                frames.append(frames[-1])
            assert cv.imwrite(str(ROOT/"logs"/("preview-"+self.name+".jpg")),np.vstack(
                [np.hstack(frames[n:n+3]) for n in range(0,len(frames),3)]))
        else:
            encode(self.name,self.frames,self.shot,self.beats,stills=self.stills,
                evidence=dict(ticket=vars(self.ticket),source=self.source,hash=self.lane.row["sha256"],
                result=self.result,bars=self.bars,geometry=self.gaps,ticks=self.ticks,
                first_frame=self.start,before_card=self.end,mode="classroom preset"))
        self.lane.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=["cat","walk"])
    p.add_argument("--source",help="Exercise another policy in preview mode only")
    p.add_argument("--preview",action="store_true")
    a=p.parse_args()
    assert a.source is None or a.preview
    Film(a.task,"steps-"+a.task,a.source).render(a.preview)

