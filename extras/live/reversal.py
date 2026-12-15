"""Show the same biped under truthful and low readings on two contrasting courses."""
from __future__ import annotations
from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
import csv
import json
from statistics import mean

import cv2 as cv
import numpy as np

from practice import ROOT, OUT, sha
from measure import spec, trial
from geometry import axes, audit
from extra_meet import plain
from lens_extra import (typefit as txt, colors, NIGHT,
    RED, MINT, white, gold, navy, AA, COLD, slash, chip, athlete, draw_bar, marque)
from track import layers, tile
from movies_extra import encode, FPS
from stairs import status

NAME="reversal"
SOURCE="cadence/nearCost/1152"
KEYS=(92001,92002)
CASES=(("actual",SOURCE),("low","low-gauge/"+SOURCE))
PALETTE=(colors[1],colors[0])
ROWS=OUT/"selection"/NAME/"starts.csv"
WEBSITE=ROOT/"player"/"practice"/"courses"


def scorecard():
    with ROWS.open() as f:
        data=list(csv.DictReader(f))
    assert len(data)==96 and sha(ROWS)==json.loads((ROWS.parent/"done.json").read_text())["starts"]
    groups={}
    for id,src in CASES:
        group=[r for r in data if r["label"]==id]
        assert [int(r["key"]) for r in group]==list(range(92001,92025))
        assert all(r["source"]==src and r["task"]=="walk" and r["level"]=="high" for r in group)
        groups[id]=[int(r["jumps"]) for r in group]
    a,b=groups.values()
    d=[i-j for i,j in zip(a,b)]
    return dict(source=SOURCE,starts=sha(ROWS),n=len(d),scores=groups,delta=mean(d),
                up=sum(x>0 for x in d),down=sum(x<0 for x in d),same=d.count(0))


class Run:
    def __init__(self,key,lane):
        self.key=key
        self.id,src=CASES[lane]
        captured=BytesIO()
        path,cfg=spec("walk",src)
        self.score,self.bars=trial(path,cfg,key,"walk","high",record=captured)
        captured.seek(0)
        with np.load(captured) as a:
            self.q=a["qpos"]
            self.dt=float(a["dt"])
            assert self.dt==.002
            self.x=self.q[:,0]-self.q[0,0]
            first=np.flatnonzero(self.bars[0]["x"]-self.x[::4]<3.6)[0]
            self.start=[self.q[:first*4+1],a["qvel"][:first*4+1],a["actions"][:first]]
        self.arrivals=[]
        prior=-1
        for b in self.bars:
            gap=b["x"]-self.x[:-1:4]
            matching=np.flatnonzero((gap<3.6)&(gap>=-1.6)&(np.arange(len(gap))*4>prior))
            self.arrivals.append(int(matching[0]*4) if len(matching) else -1)
            prior=b["passed"] if b["passed"]>=0 else len(self.x)
        assert self.arrivals[0]==first*4
        self.pose,self.radii,_,dt=axes("walk",self.q)
        assert dt==self.dt
        self.end=len(self.q)-1
        assert self.end<=10000 and self.end*self.dt==self.score["seconds"]
        # Verify that the downloadable movie uses the browser recordings.
        name="walk-high-"+str(key)
        js=WEBSITE/(name+".js")
        raw=json.loads(js.read_text().split('["'+name+'"]=',1)[1].strip().removesuffix(";"))
        clip=raw["clips"]["race" if lane==0 else "raceLowCue"]
        assert raw["sources"]["race"]==SOURCE and clip["digest"]==self.score["digest"]
        assert clip["jumps"]==self.score["jumps"]
        self.info=plain(dict(key=key,source=src,hash=sha(path),score=self.score,bars=self.bars,
                role=self.id,clip=sha(js),prefix_steps=int(first)))
        z=self.pose[:,:,0,1]
        assert (self.pose[0,0,1,1]>z[0,0]) and np.isfinite(self.pose).all()


class Heat:
    def __init__(self,key):
        self.key=key
        self.lanes=[Run(key,j) for j in (0,1)]
        a,b=self.lanes
        assert a.info["hash"]==b.info["hash"]
        for i,j in zip(a.start,b.start):
            np.testing.assert_array_equal(i,j)
        assert [(r["x"],r["height"]) for r in a.bars]==[(r["x"],r["height"]) for r in b.bars]
        self.cm=[round(100*r["height"]) for r in a.bars]
        self.end=min(a.end,b.end)
        self.last=int(a.end<b.end)
        assert self.lanes[self.last].end==10000 and self.end<10000
        self.close=self.end+360   # keep both lanes for 720 ms beyond the fall
        # All views share one physical scale. Mean only the camera centre, never a pose.
        positions=np.array([np.pad(r.x,(0,10000-r.end),mode="edge") for r in self.lanes])
        smooth=np.ones(121)/121
        targets=[positions.mean(0),positions[self.last]]
        self.xcam=[np.convolve(np.pad(x,60,mode="edge"),smooth,"valid") for x in targets]
        self.poses=max(l.pose[:,:,:,1].max() for l in self.lanes)+.258
        self.scale=min(117.,258/self.poses)
        self.tights=self.scale*2.05

    def arena(self,index,rate,frame):
        f=index*self.lanes[0].dt
        fixed=index<=800 and rate==1
        close=index>self.close
        who=(self.last,) if close else (0,1)
        end=852
        s=self.tights if close else (48 if fixed else self.scale)
        bases=(end-294,end) if not close else (end,end)
        left=-7. if fixed else self.xcam[int(close)][index]-742/s
        sky,rail,track=layers(0)
        frame[:340]=sky[:,min(60,max(0,round(left*.76))):][:,:1920]
        tile(frame[340:396],rail,left*12)
        # The ground repeats every 38 m. Keep paint fixed in the physical frame.
        cv.warpAffine(track,np.array([[s*38/track.shape[1],0,-(left%38)*s],[0,1.,0]]),
            (1920,546),dst=frame[396:942],flags=cv.INTER_LINEAR,borderMode=cv.BORDER_WRAP)
        # Crop the far strip for a taller view of the two lanes.
        if not close:
            # Copy before resizing because the two regions overlap.
            copy=frame[340:396].copy()
            frame[240:296]=copy
            frame[296:942]=cv.resize(frame[396:942],(1920,646))
        lines=[398,924] if close else [302,596,890]
        for y in lines:
            cv.line(frame,(0,y),(1919,y),white,4,AA)
        for i in range(int(left)-1,int(left+1920/s)+2):
            x=round(s*(i-left))
            for y in lines:
                cv.line(frame,(x,y),(x,y+(-1 if y>800 else 1)*(11 if i%5 else 24)),white,3,AA)
            if i==0 and x>0:
                cv.line(frame,(x,lines[0]),(x,lines[-1]),white,5,AA)
            if i>=0 and i%5==0 and 68<=x<=1852:
                chip(frame,"START" if i==0 else f"{i} m",x-62,lines[0]-52,124,white,navy,23)
        for j in who:
            r=self.lanes[j]
            step=min(index,r.end)
            base=bases[j]
            c=PALETTE[j]
            x=(r.x[step]-left)*s
            assert 75<x<1845,(self.key,index,j,x)
            p=r.pose[step]*[s,-s]+[-left*s,base]
            athlete(frame,"walk",p,c,s,base,x,f)
            for k,b in enumerate(r.bars):
                xx=(b["x"]-left)*s
                if -87<xx<2007:
                    state,_=status(b,step)
                    col=RED if state=="Contact" else MINT if state=="Jump" else gold
                    draw_bar(frame,xx,base,b["height"],s,
                             "hit" if state=="Contact" else "clear" if state=="Jump" else None)
                    if 82<xx<1838:
                        chip(frame,f"{self.cm[k]} cm",round(xx)-76,base+7,152,col,navy,22)
                    if 0<=b["hit"]<=step<b["hit"]+95:
                        y=base-b["height"]*s
                        kappa=(step-b["hit"])/95
                        for angle in np.linspace(-2.84,-.28,7):
                            v=np.array([np.cos(angle),np.sin(angle)])
                            a=np.array([xx,y])+v*(14+54*kappa)
                            cv.line(frame,tuple(np.rint(a).astype(int)),tuple(np.rint(a+v*14).astype(int)),white,3,AA)
            tag="TRUE" if j==0 else "READS 12"
            if step==r.end and not r.score["finish"]:
                tag="FELL"
            chip(frame,tag,26,base-134,214,RED if tag=="FELL" else c)
        frame[934:]=navy
        frame[931:935]=gold
        for k,cm in enumerate(self.cm):
            x=117+k*237
            txt(frame,f"#{k+1}   {cm} cm",x+91,960,23,gold,.5,"BlackItalic")
            for j,r in enumerate(self.lanes):
                y=1003+j*43
                b=r.bars[k]
                state,col=status(b,min(index,r.end))
                if not state:
                    if index>=r.end or index==10000:
                        state="—"
                        col=COLD
                    elif 0<=r.arrivals[k]<=index:
                        state="Read "+str(12 if j else cm)
                        col=white
                elif state in ("In play","Passed") and index>=r.end:
                    state="No credit"
                    col=COLD
                frame[y-16:y+16,x-11:x-5]=PALETTE[j]
                txt(frame,state or "·",x+91,y,25,col,.5,"Black",191)
        frame[:115]=navy
        marque(frame,"TRUTH OR TWELVE?","THE IMPOSSIBLE OLYMPICS",662)
        for j,r in enumerate(self.lanes):
            x=696+432*j
            n=sum(status(b,index)[0]=="Jump" for b in r.bars)
            frame[18:100,x:x+8]=PALETTE[j]
            txt(frame,"REAL HEIGHT" if not j else "ALWAYS 12 cm",x+25,36,25,PALETTE[j],face="BlackItalic")
            below=f"{r.x[min(index,r.end)]:.2f} m" if index<r.end or r.score["finish"] else f"Fell at {r.end*.002:.2f} s"
            txt(frame,below,x+22,78,29,white,width=237)
            txt(frame,f"{n}/7",x+385,57,54,white,1.,"BlackItalic")
        frame[19:99,1567:1570]=COLD
        txt(frame,f"{f:.2f} s",1887,43,43,white,1.,"BlackItalic")
        txt(frame,"START "+str(self.key),1887,87,24,COLD,1.)
        chip(frame,"¼ SPEED   /   REPLAY" if rate==4 else "SELECTED PRACTICE",39,140,352,gold,navy,24)
        if close:
            chip(frame,"BLUE CAMERA" if self.last==0 else "ORANGE CAMERA",1540,140,337,PALETTE[self.last],navy)
        return frame



def make_plan(heats):
    cuts=[]
    stills=[]
    beats=[]
    for key,h in heats.items():
        stills.append(len(cuts)+25)
        beats.append((len(cuts),"intro"))
        cuts.extend([(key,"before",0)]*167)
        first=len(cuts)
        beats.append((first,"go"))
        stills.extend(first+k for k in (65,150,374,807,1000))
        cuts.extend((key,"run",i*10) for i in range(1001))
        for j,r in enumerate(h.lanes):
            for b in r.bars:
                if b["hit"]>=0:
                    beats.append((first+int(b["hit"]//10),3))
                elif b["jump"] and j==h.last:
                    beats.append((first+int(max(b["check"],b["passed"])//10),1))
                if b["cross"]>=0 and j==h.last:
                    stills.append(first+round(b["cross"]/10))
        beats.append((len(cuts),"end"))
        cuts.extend([(key,"frozen",10000)]*62)
        # Rewind one second around a real contact. Never blend joint states.
        bump=next(b for b in h.lanes[1].bars if b["hit"]>=0)
        touch=int(bump["hit"])
        left=touch-198
        assert left>0 and touch+287<h.close
        beats.append((len(cuts)+80,3))
        stills.extend(len(cuts)+i for i in (5,79,181))
        cuts.extend((key,"review",round(left+2.5*i)) for i in range(193))
        stills.append(len(cuts)+10)
        cuts.extend([(key,"after",10000)]*155)
    stills.append(len(cuts)+130)
    beats.append((len(cuts),"end"))
    cuts.extend([(0,"numbers",0)]*365)
    return cuts,sorted(set(stills)),sorted(beats)


class Film:
    def __init__(self):
        self.table=scorecard()
        self.heats={k:Heat(k) for k in KEYS}
        for key,h in self.heats.items():
            for r in h.lanes:
                assert self.table["scores"][r.id][key-KEYS[0]]==r.score["jumps"]
                with ROWS.open() as f:
                    row=next(z for z in csv.DictReader(f) if z["label"]==r.id and int(z["key"])==key)
                    assert row["digest"]==r.score["digest"]
        self.cuts,self.stills,self.beats=make_plan(self.heats)
        self.record=plain(dict(selected=True,cohort="practice",frames=self.cuts,benchmark=self.table,
             lanes=[r.info for h in self.heats.values() for r in h.lanes]))
        self.cache={}

    def frame(self,i):
        key,part,tick=self.cuts[i]
        if part in ("run","review"):
            return self.heats[key].arena(tick,1 if part=="run" else 4,np.empty((1080,1920,3),np.uint8))
        if (key,part) not in self.cache:
            self.cache[key,part]=self.still(key,part,tick)
        return self.cache[key,part]

    def still(self,key,part,tick):
        im=np.empty((1080,1920,3),np.uint8)
        if part=="numbers":
            self.heats[KEYS[0]].arena(1670,4,im)
            im[:]=cv.addWeighted(im,.22,np.full_like(im,NIGHT),.78,0)
            im[72:994,121:1799]=navy
            im[76:81,121:1799]=gold
            d=self.table
            txt(im,"TWO CHOSEN RACES    /    ALL 24 PRACTICE STARTS",960,160,33,gold,.5,"BlackItalic")
            txt(im,"When does the truth help?",960,262,71,white,.5,"BlackItalic")
            for j,(l,id) in enumerate(CASES):
                y=377+112*j
                lab="Real height" if j==0 else "Always 12 cm"
                col=PALETTE[j]
                v=mean(d["scores"][l])
                txt(im,lab,235,y,40,col,face="BlackItalic")
                im[y-22:y+22,628:1355]=NIGHT
                im[y-22:y+22,628:628+round(727*v/7)]=col
                txt(im,f"{v:.2f} / 7",1675,y,52,white,1.,"BlackItalic")
            txt(im,"Average verified jumps per 20 s course, including falls.",960,579,30,COLD,.5,"Heavy")
            for j,(n,lab,col) in enumerate(((d["up"],"More with truth",MINT),(d["same"],"Ties",white),
                                              (d["down"],"Fewer with truth",PALETTE[1]))):
                x=430+530*j
                txt(im,str(n),x,719,78,col,.5,"BlackItalic")
                txt(im,lab,x,809,33,col,.5)
            cv.line(im,(238,880),(1682,880),COLD,1,AA)
            txt(im,"ONE FROZEN BIPED      /      STARTS 92001–92024      /      30–42 CM      /      DEVELOPMENT",
                960,934,26,gold,.5,"BlackItalic")
            return im
        h=self.heats[key]
        h.arena(tick,1,im)
        if part=="frozen":
            return im
        # Dim the background including lane labels. A full-width panel keeps
        # the two edge tags from peeking out beside the summary.
        im[230:860]=cv.addWeighted(im[230:860],.27,np.full_like(im[230:860],NIGHT),.73,0.)
        im[280:805]=navy
        im[280:288,145:1775]=gold
        a,b=h.lanes
        idx=KEYS.index(key)+1
        if part=="before":
            txt(im,f"RACE {idx} OF 2     /     SELECTED PRACTICE START {key}",960,371,33,gold,.5,"BlackItalic")
            title="Can one biped beat its twin?" if idx==1 else "Same weights. Another course."
            txt(im,title,960,485,68,white,.5,"BlackItalic")
            txt(im,"Blue reads the height.",610,589,39,PALETTE[0],.5,"BlackItalic")
            txt(im,"Orange always reads 12 cm.",1305,589,39,PALETTE[1],.5,"BlackItalic")
            txt(im,"Seven solid hurdles    /    Same starting pose    /    Most verified jumps wins",
                960,723,32,COLD,.5,"Heavy",1440)
        else:
            j=next(i for i,v in enumerate(b.bars) if v["hit"]>=0)
            txt(im,f"HURDLE {j+1}    /    {h.cm[j]} cm",960,370,38,gold,.5,"BlackItalic")
            first="Orange hit the hurdle and fell." if idx==1 else "Orange hit the hurdle and kept running."
            txt(im,first,960,468,54,white,.5,"BlackItalic",1440)
            for k,r in enumerate(h.lanes):
                x=600+k*720
                n=r.score["jumps"]
                txt(im,f"{n} / 7",x,604,65,PALETTE[k],.5,"BlackItalic")
                tag="Finished" if r.score["finish"] else f"Fell at {r.score['seconds']:.2f} s"
                txt(im,tag,x,707,33,white,.5)
        return im

    def show(self,preview,destination=ROOT/'films'):
        print(self.table,flush=True)
        if preview:
            rows=[]
            for i in self.stills:
                rows.append(cv.resize(self.frame(i),(400,225),interpolation=cv.INTER_AREA))
            while len(rows)%5:
                rows.append(np.zeros_like(rows[-1]))
            assert cv.imwrite(str(ROOT/"logs/preview-reversal.jpg"),
                np.vstack([np.hstack(rows[n:n+5]) for n in range(0,len(rows),5)]))
            return
        encode(NAME,len(self.cuts),self.frame,self.beats,destination=destination,stills=self.stills,evidence=self.record)


def verify_movie(raw):
    film=Film()
    assert film.record==raw
    rows=[]
    for k,h in film.heats.items():
        assert [tick for key,part,tick in film.cuts if k==key and part=="run"]==list(range(0,10001,10))
        for r in h.lanes:
            rows.extend(audit(NAME+" "+str(k)+" "+r.id,"walk",r.q,r.bars))
    assert all(not b["overlap"] for b in rows if b["verified"])
    assert sum(b["verified"] for b in rows)==sum(lane["score"]["jumps"] for lane in raw["lanes"])
    return rows


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--preview",action="store_true")
    p.add_argument("--out",type=Path,default=ROOT/"films")
    a=p.parse_args()
    Film().show(a.preview,a.out)

