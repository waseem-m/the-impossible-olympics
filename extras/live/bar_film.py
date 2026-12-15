"""Height lesson. A single frozen policy sees three readings on a common clock."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import cv2 as cv
import numpy as np
import mujoco as mj
from practice import OUT,ROOT,environment,sha
from measure import spec
from probe import group
from lens_extra import (snapshot,colors,navy,white,gold,CHARCOAL,typefit as txt,
                        chip,marque,draw_bar,athlete,slash,AA,MINT,RED,point,COLD,ink,layers)
from movies_extra import encode,DEST,FPS

CORRECT=("low","mid","high")
FALSE=("under","fixedHigh","high")
TOP=259
DIST=239
ANCHOR=1055
BAR_Y=469
ACCENT=ink("f9c277")


class RunFilm:
    def __init__(self,records,task,key,specialist=False):
        plan=json.loads((records/"plan.json").read_text())
        entries=[o for o in plan["entries"] if o[1]==task]
        assert len(entries)==1 and plan["complete"] and not plan["fast"]
        label,task,source=entries[0]
        f,cfg=spec(task,source)
        assert sha(f)==plan["weights"][source]
        rows=list(csv.DictReader((records/"branches.csv").open()))
        self.rows={r["branch"]:r for r in rows if int(r["key"])==key and r["task"]==task}
        self.task,self.key=task,key
        self.scale=117 if task=="cat" else 91
        self.modelname=source
        self.athlete = None
        if specialist:
            roster=json.loads((ROOT/"live"/"specialists"/"roster.json").read_text())
            selected=roster["runners"][roster["lab"][task]]
            assert key==81001 and sha(f)==selected["sha256"]
            self.athlete=selected["name"]
        self.env=e=environment(cfg)
        e.reset(options=dict(key=key,height="varied"))
        self.dt=e.model.opt.timestep
        self.pose={}
        self.positions={}
        self.gaps={}
        self.times={}
        self.origin=None
        for n in dict.fromkeys((*CORRECT,*FALSE)):
            row=self.rows[n]
            assert row["collision"]=="1"
            with np.load(records/f"{task}-{key}-{n}.npz") as z:
                q,v,dt,offset=z["q"],z["v"],float(z["dt"]),int(z["appearance"])
                assert dt==self.dt and offset>0
                assert hashlib.sha256(q.tobytes()+v.tobytes()).hexdigest()==row["digest"]
                assert float(z["marker"])==float(row["bar"])
                if self.origin is not None:
                    assert self.origin==offset
                    np.testing.assert_array_equal(self.positions["low"][:offset+1],q[:offset+1])
                self.origin=offset
                self.gaps[n]=z["gap"]
                self.positions[n]=q
                self.times[n]=dict((k,int(row[k])) for k in ("cross","peak_at","impact","passed","landed","off"))
                self.pose[n]={}
        self.textures=self.stage()
        self.cache={}
        self.first=max(0,self.origin-round(.15/self.dt))
        # Every lane stays on the same clock, including the missed approaches.
        # No motion is added between the MuJoCo integration ticks.
        targets=[t[k] for t in self.times.values() for k in ("cross","peak_at","impact","passed","landed") if t[k]>0]
        if not targets:
            raise ValueError("No runner approached the bar")
        self.end=max(targets)+round(.23/self.dt)
        # Keep helmets and decorative ears inside their own lanes even
        # during a badly tilted landing. This fixes one scale for BOTH cuts.
        heights=[]
        for n,q in self.positions.items():
            for k in range(self.first,min(len(q),self.end+1),max(1,round(.005/self.dt))):
                heights.append(float(np.max(self.get_pose(n,k)[:,:,1])))
        self.scale=min(self.scale,int(210/(max(heights)+(.32 if task=="cat" else .24))))
        self.length=round((self.end-self.first)*self.dt*FPS*4)
        self.stats=169
        self.intro=114
        self.cut=self.intro+self.length+self.stats
        self.total=2*self.cut

    def stage(self):
        sky,rail,tex=layers(0)
        im=np.empty((1080,1920,3),np.uint8)
        im[:TOP-40]=cv.resize(sky[60:,:1920],(1920,TOP-40))
        im[TOP-40:TOP]=cv.resize(rail[:,:1920],(1920,40))
        im[TOP:TOP+3*DIST]=cv.resize(tex[:,:1920],(1920,3*DIST))
        im[TOP+3*DIST:]=navy
        for i in range(3):
            base=BAR_Y+i*DIST
            cv.line(im,(0,base+4),(1920,base+4),ACCENT,2,AA)
            cv.line(im,(0,base-210),(1920,base-210),white,4,AA)
            for k in range(-10,11):
                x=ANCHOR+k*self.scale
                cv.line(im,(x-8,base+23),(x+5,base+9),white,3,AA)
        return im

    def tick(self,i):
        swapped=i>=self.cut
        k=i%self.cut
        phase="intro" if k<self.intro else "freeze" if k>=self.intro+self.length else "play"
        j=self.first+round(max(0,k-self.intro)/(4*FPS*self.dt))
        return swapped,phase,j

    def get_pose(self,n,t):
        if t not in self.pose[n]:
            e=self.env
            self.pose[n][t]=snapshot(e.model,e.view,e.ids,self.positions[n][t],e.x0)
        return self.pose[n][t]

    def marks(self,im,x,base,z,s):
        gap=max(0.,z)
        y=round(base-gap*s)
        for pt in range(y,base,8):
            cv.line(im,(x,pt),(x,min(pt+4,base)),white,3,AA)
        for zz in (y,base):
            cv.line(im,(x-10,zz),(x+10,zz),white,3,AA)

    def frame(self,f):
        swapped,phase,tick=self.tick(f)
        freeze=phase=="freeze"
        if phase!="play" and (swapped,phase) in self.cache:
            return self.cache[swapped,phase]
        im=self.textures.copy()
        s=self.scale
        label="CAT" if self.task=="cat" else "BIPED"
        title="SAME 40 CM HURDLE" if swapped else "THREE REAL HEIGHTS"
        if self.athlete:
            label=self.athlete.upper()+"    /    "+label
        marque(im,title,subtitle="THE HEIGHT TEST    /    "+label,length=810)
        note="SELECTED EXAMPLE" if self.key!=81001 else "FILMED START"
        chip(im,f"{note}    /    {self.key}",855,22,466,gold,navy,24)
        status="FREEZE" if freeze else "GET READY" if phase=="intro" else "¼ SPEED"
        timing="" if phase!="play" else f"    {tick*self.dt:.2f} s"
        chip(im,status+timing,1408,22,463,white,navy,26)
        headline=("Only the reading changes" if swapped else "One runner, three jumps?")
        if freeze:
            headline="First hurdle results" if swapped else "Peak gap above the ground"
        if phase!="play":
            slash(im,485,134,939,77,navy,35)
            txt(im,headline,955,171,38,white,.5,"BlackItalic",860)
        which=FALSE if swapped else CORRECT
        for i,n in enumerate(which):
            row,a=self.rows[n],self.times[n]
            q=self.positions[n]
            h=int(row["height_cm"])*.01
            x=float(row["bar"])
            base=BAR_Y+i*DIST
            c=colors[i]
            hit=a["impact"]>=0
            jump=bool(int(row["jump"]))
            focus=(a["impact"] if hit else a["peak_at"])
            if focus<0:
                focus=len(q)-1
            j=focus if freeze else min(len(q)-1,tick)
            post=hit and j>=a["impact"]
            cleared=a["passed"]>=0 and j>=a["passed"] and not post
            # The yellow line marks the physical height, from floor to box top.
            for at in range(ANCHOR-148,ANCHOR+150,17):
                y=round(base-s*h)
                cv.line(im,(at,y),(at+8,y),gold,2,AA)
            origin=ANCHOR-s*x
            xx=origin+s*(q[j,0]-self.env.x0)
            p=self.get_pose(n,j)*[s,-s]+[origin,base]
            if a["off"]>=0 and a["off"]<=j:
                for k in range(a["off"],min(j,a["landed"] if a["landed"]>=0 else j),round(.035/self.dt)):
                    pt=point((origin+s*(q[k,0]-self.env.x0),base-s*self.get_pose(n,k)[0,:,1].mean()))
                    cv.circle(im,pt,5,navy,-1,AA)
                    cv.circle(im,pt,3,white,-1,AA)
            athlete(im,self.task,p,c,s,base,xx,j*self.dt)
            draw_bar(im,ANCHOR,base,h,s,"hit" if post else "clear" if cleared or (freeze and jump) else None)
            slash(im,-42,base-177,353,145,navy,33)
            slash(im,267,base-177,42,145,c,33)
            txt(im,f"{row['height_cm']} cm",32,base-132,42,white,face="BlackItalic")
            txt(im,f"Reads {row['reading_cm']} cm",33,base-73,27,c,face="BlackItalic")
            if freeze and jump:
                assert abs(self.gaps[n][j]-float(row["peak_gap"]))<1e-8
                self.marks(im,round(max(ANCHOR+205,float(p[:,:,0].max())+27)),base,self.gaps[n][j],s)
            if freeze or post:
                slash(im,1504,base-174,505,143,navy,33)
                if freeze and jump:
                    precision=1 if self.athlete else 0
                    txt(im,f'{100*float(row["peak_gap"]):.{precision}f} cm gap',1560,base-130,37,MINT,face="BlackItalic")
                    txt(im,f'{float(row["flight"]):.2f} s in flight',1560,base-78,25,COLD)
                else:
                    txt(im,"Bar hit" if post else "No jump",1560,base-125,36,RED,face="BlackItalic")
                    txt(im,"First contact" if freeze and post else "No jumping credit",1560,base-76,24,COLD)
        chip(im,"CUE EXPERIMENT",38,1005,338,navy,gold,23)
        line="Every lane uses the same frozen policy and identical starting state."
        if swapped:
            line="Every obstacle is now 40 cm tall. Which readings will get the runner across?"
        if phase=="play":
            line="Watch the trailing foot. A single touch rules out the jump." if swapped else "The dashed lines mark the tops of the solid bars. Watch the gap under the feet."
        if freeze:
            line="Each lane freezes at its own maximum floor gap near the bar, or at contact."
        txt(im,line,405,1029,28,white,face="Heavy",width=1458)
        if phase!="play":
            self.cache[swapped,phase]=im
        return im

    def make(self,name,preview):
        crossing=self.times["high"]["cross"]
        at=self.intro+round((max(crossing,self.origin)-self.first)*self.dt*4*FPS)
        indices=[0,min(at,self.cut-1),self.cut-3,self.cut,self.cut+min(at,self.cut-1),self.total-3]
        if preview:
            images=[cv.resize(self.frame(i),(608,342),interpolation=cv.INTER_AREA) for i in indices]
            grid=np.vstack([np.hstack(images[i:i+3]) for i in [0,3]])
            cv.imwrite(str(ROOT/"logs"/("preview-"+name+".jpg")),grid,[cv.IMWRITE_JPEG_QUALITY,95])
        else:
            beats=[(0,"intro"),(self.intro,"go"),(self.cut-self.stats,1),
                   (self.cut,"intro"),(self.cut+self.intro,"go"),(self.total-self.stats,"end")]
            record=dict(key=self.key,task=self.task,source=self.modelname,selection=self.key!=81001,
                        branches=[self.rows[n] for n in dict.fromkeys((*CORRECT,*FALSE))],
                        start=self.first,dt=self.dt,speed=.25,intro=self.intro,length=self.length,freeze=self.stats)
            if self.athlete:
                record["athlete"]=self.athlete
            encode(name,self.total,self.frame,beats,stills=indices,evidence=record)
        self.env.close()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path,help="A probe folder under results/examples")
    p.add_argument("task",choices=["cat","walk"])
    p.add_argument("name")
    p.add_argument("--key",type=int,default=81001)
    p.add_argument("--preview",action="store_true")
    p.add_argument("--specialist",action="store_true",help="Check against the selected height specialist and display its name")
    a=p.parse_args()
    RunFilm(OUT/"examples"/a.folder,a.task,a.key,a.specialist).make(a.name,a.preview)

