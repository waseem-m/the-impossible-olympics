"""Two existing PPO runs, every saved update and the same first approach."""
import argparse
from pathlib import Path
from hashlib import sha256
import numpy as np
import cv2 as cv
from lens_extra import (navy,gold,colors,MINT,white,RED,COLD,AA,typefit as text,
                        slash,point,marque,chip,draw_bar,athlete,layers)
from movies_extra import FPS,encode
from extra_meet import plain
from geometry import axes,distance
from practice import ROOT,OUT,sha
from tools.development import DATA,audit,rows


def records(src,task):
    summary=[s for s in rows(src/"summary.csv") if s["task"]==task]
    physical=[s for s in rows(src/"branches.csv") if s["task"]==task and s["key"]=="81001"]
    items=[]
    for row in summary:
        a=dict(details=row)
        for branch in ("high","low"):
            r,=[s for s in physical if s["updates"]==row["updates"] and s["branch"]==branch]
            with np.load(src/f"{task}-{r['updates']}-{branch}.npz") as z:
                q,v=z["q"],z["v"]
                dt=float(z["dt"])
                assert sha256(q.tobytes()+v.tobytes()).hexdigest()==r["digest"]
                see=int(z["appearance"])
                bar=float(z["marker"])
                h=.4 if branch=="high" else .12
                assert int(r["height_cm"])==int(r["reading_cm"])==round(h*100)
                cross=int(r["cross"])
                p,rad,_,t=axes(task,q[:min(len(q),see+round(3.4/dt))])
                assert dt==t
                p[...,0]-=bar
                g=(p[...,1].min(axis=-1)-rad).min(axis=-1)
                np.testing.assert_allclose(g,z["gap"][:len(g)],atol=1.e-9)
                if int(r["jump"]):
                    assert distance(p,rad,0.,h).min()>=-1.e-8
                a[branch]=dict(positions=p,gap=g,x=q[:len(g),0]-q[0,0]-bar,dt=dt,source=r,
                               height=h,appearance=see,cross=cross,impact=int(r["impact"]),
                               passed=int(r["passed"]),jump=int(r["jump"]))
        assert a["high"]["appearance"]==a["low"]["appearance"]
        assert a["high"]["cross"]>0
        items.append(a)
    assert len({v["high"]["cross"] for v in items})==1
    return items


def schedule(items):
    high=items[0]["high"]
    center=high["cross"]
    dt=high["dt"]
    start=max(high["appearance"]-round(.07/dt),center-round(1.15/dt))
    finish=center+round(.58/dt)
    seq=[]
    stops=[]
    last=len(items)-1
    def stay(tag,k,t,n):
        stops.append((len(seq),tag,k))
        seq.extend([(tag,k,t)]*n)
    def move(tag,k):
        stops.append((len(seq),tag,k))
        for j in range(round((finish-start)*dt*FPS*3)+1):
            seq.append((tag,k,start+round(j/(3*FPS*dt))))
    stay("intro",0,start,119)
    move("before",0)
    for i in range(len(items)):
        stay("clock",i,center,96 if i in (0,last) else 43)
    move("after",last)
    stay("summary",last,center,168)
    return seq,stops


def stage(s):
    sky,rail,track=layers(0)
    im=np.empty((1080,1920,3),np.uint8)
    im[:178]=cv.resize(sky[90:,:1920],(1920,178))
    im[178:219]=cv.resize(rail[:,:1920],(1920,41))
    im[219:822]=cv.resize(track[:,:1920],(1920,603))
    im[822:]=navy
    for base in (482,782):
        cv.line(im,(0,base+5),(1920,base+5),(164,191,237),3,AA)
        cv.line(im,(0,base-261),(1920,base-261),white,4,AA)
        for i in range(-10,11):
            x=968+i*s
            cv.line(im,(x-9,base+29),(x+6,base+12),white,3,AA)
    return im


class Movie:
    def __init__(self,src):
        audit(src)
        self.src=src
        self.shots=[]
        self.cache={}
        self.tones=[]
        self.stills=[]
        self.items={}
        self.texture={}
        self.scales={}
        self.checks={}
        for task in ("cat","walk"):
            items=records(src,task)
            self.items[task]=items
            seq,shots=schedule(items)
            offset=len(self.shots)
            self.shots.extend((task,*x) for x in seq)
            first=items[0]["high"]
            heights=[]
            for pack in items:
                for b in ("low","high"):
                    p=pack[b]["positions"]
                    heights.append(p[first["appearance"]-4:,...,1].max())
            # Fixed scale over clips, including the worst recorded landing.
            s=min(141 if task=="cat" else 118,int(255/(max(heights)+(.34 if task=="cat" else .22))))
            self.texture[task]=stage(s)
            self.scales[task]=s
            for i,t,k in shots:
                signal=dict(intro="intro",before="go",after="go",clock="tick",summary="end")[t]
                self.tones.append((offset+i,signal))
                if t=="clock" and k in (0,1,len(items)//2,len(items)-1) or t in ("summary","intro"):
                    self.stills.append(offset+i+3)
                if t=="after":
                    self.stills.append(offset+i+round((first["cross"]-seq[i][2])*first["dt"]*3*FPS))
            self.checks[task]=dict(first=offset,length=len(seq),shots=shots,scale=s,
                                   hashes=[r["details"]["hash"] for r in items],
                                   starts=[r["high"]["source"]["pre"] for r in items])
        self.proof=plain(dict(timeline=self.checks,clock="first high crossing",key=81001,
                              source=sha(src/"done.json"),frames=len(self.shots)))

    def footer(self,im,task,k):
        items=self.items[task]
        row=items[k]["details"]
        n=int(row["n"])
        text(im,f"SEPARATE MARKER TEST    /    {n} STARTS",42,866,26,gold,face="BlackItalic")
        text(im,"Mean peak floor gap with no collision",42,908,27,white)
        text(im,"40 cm reading",46,958,25,colors[1])
        text(im,"12 cm reading",46,1006,25,colors[0])
        text(im,f'{float(row["c"]):.1f} cm',510,957,30,colors[1],1,"BlackItalic")
        text(im,f'{float(row["a"]):.1f} cm',510,1005,30,colors[0],1,"BlackItalic")
        high=max(65,10*np.ceil(max(float(u["details"][b]) for u in items for b in ("a","c"))/10))
        x=lambda i:round(598+700*i/(len(items)-1))
        y=lambda val:round(1017-152*float(val)/high)
        for z in range(0,int(high)+1,20):
            cv.line(im,(598,y(z)),(1298,y(z)),(113,74,42),2,AA)
            text(im,str(z),575,y(z),18,COLD,1)
        for j,col in (("c",colors[1]),("a",colors[0])):
            for m in range(k+1):
                pt=(x(m),y(items[m]["details"][j]))
                if m:
                    cv.line(im,prev,pt,col,5,AA)
                cv.circle(im,pt,10 if m==k else 5,col,-1,AA)
                prev=pt
        text(im,"0",x(0),1043,20,COLD,.5)
        text(im,"EXTRA PPO UPDATES",947,1043,20,COLD,.5)
        text(im,items[-1]["details"]["updates"],x(len(items)-1),1043,20,COLD,.5)
        text(im,"REAL HURDLES",1410,871,26,gold,face="BlackItalic")
        for name,h,j in (("high",40,0),("low",12,1)):
            text(im,f"{h} cm jumps",1410,934+j*66,28,white)
            text(im,row[name]+" / "+str(n),1862,934+j*66,37,MINT,1,"BlackItalic")

    def frame(self,i):
        task,tag,k,t=self.shots[i]
        static=tag in ("intro","clock","summary")
        if static and (task,tag,k) in self.cache:
            return self.cache[task,tag,k]
        im=self.texture[task].copy()
        items=self.items[task]
        row=items[k]["details"]
        s=self.scales[task]
        label="CAT" if task=="cat" else "BIPED"
        marque(im,"LEARNING TO READ HEIGHT",subtitle="TRAINING ROOM    /    "+label,length=790)
        chip(im,f'{int(row["decisions"]):,} EXTRA DECISIONS',810,25,544,white,navy,25)
        dt=items[k]["high"]["dt"]
        note="FIXED CLOCK" if tag in ("clock","summary") else "READY" if static else "⅓ SPEED"
        chip(im,note+f"   /   {t*dt:.2f} s",1380,25,493,gold,navy,26)
        msg=dict(intro="These two athletes are the same runner. Will they jump differently?",
                 before="Before practice, the controller ignores the height reading.",
                 clock="Same instant on start 81001. Only the amount of practice changes.",
                 after="Final checkpoint. The 40 cm response was held fixed during training.",
                 summary="One filmed start above. Other starts below. Every collision counts.")[tag]
        slash(im,249,139,1422,62,navy,39)
        text(im,msg,960,170,30,white,.5,"BlackItalic",1330)
        for j,name in enumerate(("high","low")):
            base=482+300*j
            sample=items[k][name]
            tick=min(t,len(sample["x"])-1)
            x=968+s*sample["x"][tick]
            p=sample["positions"][tick]*[s,-s]+[968,base]
            c=colors[1-j]
            hit=0<=sample["impact"]<=tick
            passed=0<=sample["passed"]<=tick
            h=sample["height"]
            for a in range(805,1130,18):
                yy=round(base-h*s)
                cv.line(im,(a,yy),(a+8,yy),gold,2,AA)
            for z in range(max(0,tick-round(.23/dt)),tick,max(1,round(.03/dt))):
                pt=point((968+s*sample["x"][z],base-s*sample["positions"][z,0,:,1].mean()))
                cv.circle(im,pt,5,navy,-1,AA)
                cv.circle(im,pt,3,white,-1,AA)
            athlete(im,task,p,c,s,base,x,tick*dt)
            draw_bar(im,968,base,h,s,"hit" if hit else "clear" if passed else None)
            slash(im,-59,base-205,397,151,navy,42)
            slash(im,253,base-205,53,151,c,42)
            text(im,f"{round(100*h)} cm",40,base-157,46,white,face="BlackItalic")
            text(im,"Fixed response" if not j else "Can change",40,base-99,25,c)
            summary=tag=="summary"
            label="FIRST HURDLE" if summary else "FLOOR GAP"
            if summary:
                val="Jump" if sample["jump"] else "Bar hit" if int(sample["source"]["hit"]) else "No jump"
            else:
                val="Contact" if hit else f"{100*max(0,sample['gap'][tick]):.1f} cm"
            slash(im,1506,base-196,501,132,navy,33)
            text(im,label,1836,base-155,23,COLD,1)
            text(im,val,1836,base-103,40,(MINT if sample["jump"] else RED) if summary else (RED if hit else c),1,"BlackItalic")
        self.footer(im,task,k)
        if static:
            self.cache[task,tag,k]=im
        return im

    def make(self,preview):
        n=len(self.shots)
        if preview:
            frames=[cv.resize(self.frame(k),(480,270),interpolation=cv.INTER_AREA) for k in sorted(self.stills)]
            while len(frames)%3:
                frames.append(frames[-1])
            assert cv.imwrite(str(ROOT/"logs"/"preview-learning.jpg"),
                np.vstack([np.hstack(frames[k:k+3]) for k in range(0,len(frames),3)]))
        else:
            assert self.src==DATA
            encode("training-room",n,self.frame,self.tones,stills=self.stills,evidence=self.proof)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--preview",action="store_true")
    cli.add_argument("--quick",action="store_true")
    a=cli.parse_args()
    assert not a.quick or a.preview
    Movie(OUT/"checks"/"development" if a.quick else DATA).make(a.preview)

