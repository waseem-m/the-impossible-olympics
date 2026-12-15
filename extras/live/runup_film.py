"""A half metre, two identical bipeds. Full contacts from the recorded layouts."""
import argparse
import csv
import numpy as np
import cv2 as cv
from movies_extra import encode,FPS
from practice_film import stage
from lens_extra import (marque,chip,draw_bar,athlete,point,slash,typefit as text,AA,
                        colors,gold,MINT,COLD,RED,navy,white)
from extra_meet import plain
from probe import take
from practice import OUT,ROOT,sha
from measure import spec
from geometry import axes,distance
from tools.positions import DEST,POLICIES,XS,audit
from tools.placements import INDEX

NAME="half-metre"
KEY=81001
DT=.002
CENTRE=968
S=117


def read(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def case():
    audit(DEST)
    task,source=POLICIES["biped"]
    file,cfg=spec(task,source)
    data=dict(task=task,source=source,key=KEY,cm=40,weights=sha(file),map=sha(INDEX),
              table=sha(DEST/"table.csv"),heats=[])
    lanes=[]
    for place in (10.,10.5):
        r,u,hit,q=take(file,cfg,KEY,("true",40,40,False),complete=True,first_x=place)
        db=OUT/"examples"/f"place-biped-81001-{round(place*10)}"/"audit.csv"
        rr=[a for a in read(db) if a["branch"]=="true"]
        assert len(rr)==33 and all(int(a["complete"]) for a in rr)
        ref,=[a for a in rr if int(a["height_cm"])==40]
        assert r["digest"]==ref["digest"] and int(ref["impact"])==hit
        assert r["bar"]==place and task=="walk" and r["observed"]
        p,radius,_,dt=axes(task,q)
        assert dt==DT
        gap=(p[...,1].min(axis=-1)-radius).min(axis=-1)
        if r["jump"]:
            assert hit<0 and distance(p,radius,place,.40).min()>=-1.e-8
        stats=dict(m=place,appearance=r["decision"]*4,hit=hit,ref=r["digest"],
            verified=r["jump"],passed=r["passed"],stable=r["landed"]+100,
            last=len(q)-1,cross=r["cross"],peak=r["peak_at"],max_gap=r["peak_gap"],
            outcomes=[int(x["jump"]) for x in rr],data=sha(db))
        data["heats"].append(stats)
        lanes.append(dict(data=stats,q=q,u=u,p=p,x=q[:,0]-q[0,0],gap=gap))
    a,b=data["heats"]
    limit=a["appearance"]
    assert a["verified"] and b["hit"]>=0 and not b["verified"]
    assert a["appearance"]<b["appearance"]<a["cross"]<b["hit"]
    np.testing.assert_array_equal(lanes[0]["q"][:limit+1],lanes[1]["q"][:limit+1])
    np.testing.assert_array_equal(lanes[0]["u"][:limit//4],lanes[1]["u"][:limit//4])
    table=[r for r in read(DEST/"table.csv") if r["label"]=="biped"]
    assert [float(r["x"]) for r in table]==list(XS) and all(int(r["n"])==24 for r in table)
    data["comparison"]=[dict(x=float(r["x"]),made=int(r["high"]),hit=int(r["high_hits"])) for r in table]
    data["lag"]=round((b["appearance"]-a["appearance"])*DT*1000)
    return lanes,data


class Shift:
    def __init__(self):
        self.lanes,self.info=case()
        self.cache={}
        self.bg=stage(S)
        self.shots=[]
        self.tones=[]
        self.stills=[]
        a,b=self.info["heats"]
        first=a["appearance"]-100
        def stay(tag,tick,n,tone="tick"):
            self.stills.append(len(self.shots)+n//2)
            self.tones.append((len(self.shots),tone))
            self.shots.extend([(tag,tick)]*n)
        def run(tick,stop):
            self.shots.extend([("motion",i) for i in range(tick,stop,2)])
        stay("start",first,132,"intro")
        run(first,a["appearance"])
        stay("first",a["appearance"],69)
        run(a["appearance"],b["appearance"])
        stay("later",b["appearance"],92)
        run(b["appearance"],a["peak"])
        stay("height",a["peak"],110)
        run(a["peak"],b["hit"])
        stay("hit",b["hit"],139)
        tick=a["stable"]+23
        run(b["hit"],tick)
        stay("finish",tick,104)
        stay("sweep",a["peak"],203,"go")
        stay("others",b["hit"],241,"end")
        self.info["frames"]=len(self.shots)
        self.info["ticks"]=self.shots
        self.proof=plain(self.info)

    def footer(self,im,tag,tick):
        a,b=self.info["heats"]
        if tag=="sweep":
            text(im,"ALL 33 HEIGHTS    /    SAME START    /    ACCURATE READINGS",65,863,27,gold,face="BlackItalic")
            for k,r in enumerate((a,b)):
                y=913+59*k
                text(im,f"{r['m']:.1f} m",75,y,31,white)
                for i,clear in enumerate(r["outcomes"]):
                    x=310+i*41
                    cv.rectangle(im,(x,y-19),(x+34,y+18),MINT if clear else RED,-1)
                    if k and (i%4==0 or i in (2,26)):
                        text(im,str(i+10),x+17,y+47,20,COLD,.5)
                text(im,f"{sum(r['outcomes'])} / 33",1838,y,36,colors[1-k],1,"BlackItalic")
            text(im,"Height (cm)",75,1020,21,COLD)
            text(im,"Green is a verified jump. Red is any miss. Each square is a separate run.",960,1051,22,white,.5)
            return
        if tag=="others":
            text(im,"24 OTHER STARTS",64,882,37,gold,face="BlackItalic")
            text(im,"40 cm bar",64,944,29,white)
            text(im,"Verified jumps",64,993,24,MINT)
            for k,r in enumerate(self.info["comparison"]):
                x=498+k*159
                accent=colors[1] if k==4 else colors[0] if k==5 else white
                n=r["made"]
                cv.rectangle(im,(x-53,905),(x+53,999),(82,54,31),-1)
                if n:
                    cv.rectangle(im,(x-53,1000-round(95*n/24)),(x+53,999),MINT,-1)
                text(im,f"{n} / 24",x,873,30,accent,.5,"BlackItalic")
                text(im,f"{r['x']:.1f} m",x,1037,25,accent,.5)
            return
        if tag in ("hit","finish") or (tag=="motion" and tick>=b["hit"]):
            text(im,"NEAR THE BAR, BOTH EXCEED 40 cm",67,884,36,gold,face="BlackItalic")
            text(im,"A high peak is only useful while the feet are over the obstacle.",67,954,29,white,width=1030)
            text(im,"Peak gap is measured within one metre of the obstacle.",67,1008,26,COLD)
            for j,r in enumerate((a,b)):
                x=1295+331*j
                text(im,f"{r['m']:.1f} m   /   PEAK GAP",x,906,23,COLD,.5)
                text(im,f"{100*r['max_gap']:.1f} cm",x,980,49,colors[1-j],.5,"BlackItalic")
            return
        text(im,"ONE FROZEN POLICY",68,882,36,gold,face="BlackItalic")
        text(im,"Same starting pose and clock",68,946,29,white)
        text(im,"The first hurdle moves by 50 cm.",68,998,27,COLD)
        for j,r in enumerate((a,b)):
            x=765+j*560
            c=colors[1-j]
            text(im,f"LANE {j+1}    /    FIRST HEIGHT READING",x,885,22,c)
            earlier=tick>=r["appearance"]
            text(im,f"{r['appearance']*DT:.3f} s" if earlier else "Waiting",x,953,44,white,face="BlackItalic")
            text(im,("Height known" if not j else f"{self.info['lag']} ms later") if earlier else "Outside 3.6 m",x,1012,27,COLD)

    def frame(self,i):
        tag,tick=self.shots[i]
        if tag in self.cache:
            return self.cache[tag]
        im=self.bg.copy()
        a,b=self.info["heats"]
        marque(im,"THE HALF-METRE TEST","THE IMPOSSIBLE OLYMPICS",735)
        chip(im,"BIPED    /    40 cm BARS",749,23,503,white,navy,26)
        note="0.2× SPEED" if tag=="motion" else "REPLAY" if tag in ("others","sweep") else "FREEZE"
        chip(im,f"{note}    /    {tick*DT:.3f} s",1276,23,583,gold,navy,28)
        msg={"start":"Same height. Same athlete. Which lane would you take?",
             "first":"At 10 metres, blue gets the first reading now.",
             "later":f"Orange sees the same height {self.info['lag']} milliseconds later.",
             "height":"Both are airborne. Watch the feet.",
             "hit":"Contact in orange. A high enough peak, at the wrong instant.",
             "finish":"A verified landing for blue. A collision and a fall for orange.",
             "sweep":"Would a shorter hurdle rescue the orange lane on this start?",
             "others":"The difference repeats on other starts. Neither distance guarantees the result."}
        wording=msg[tag] if tag!="motion" else "One start    /    81001      ·      One policy    /    flight/focus/512"
        if tag=="motion" and tick>=b["hit"]:
            wording="Watch what happens at landing."
        slash(im,190,139,1540,62,navy,39)
        text(im,wording,960,170,31,white,.5,"BlackItalic",1462)
        for k,track in enumerate(self.lanes):
            r=track["data"]
            base=482+k*300
            c=colors[1-k]
            t=min(tick,r["last"])
            shift=CENTRE-10*S
            bx=round(shift+S*r["m"])
            x=shift+S*track["x"][t]
            p=track["p"][t]*[S,-S]+[shift,base]
            for j in range(775,1197,19):
                yy=round(base-.40*S)
                cv.line(im,(j,yy),(j+8,yy),gold,2,AA)
            for j in range(max(0,t-172),t,13):
                pt=point((shift+S*track["x"][j],base-S*track["p"][j,0,:,1].mean()))
                cv.circle(im,pt,5,navy,-1,AA)
                cv.circle(im,pt,3,white,-1,AA)
            hit=0<=r["hit"]<=t
            ok=bool(r["verified"] and t>=max(r["stable"],r["passed"]))
            athlete(im,"walk",p,c,S,base,x,t*DT)
            draw_bar(im,bx,base,.4,S,"hit" if hit else "clear" if ok else None)
            if hit and t==r["hit"]:
                cv.circle(im,(bx-5,base-round(S*.4)),44,white,3,AA)
            slash(im,-65,base-205,336,151,navy,42)
            slash(im,197,base-205,53,151,c,42)
            text(im,"RUN-UP",37,base-166,23,COLD)
            text(im,f"{r['m']:.1f} m",37,base-105,45,c,face="BlackItalic")
            slash(im,1511,base-196,484,131,navy,36)
            label="JUDGEMENT" if hit or ok else "FLOOR GAP"
            value="Fall" if t<tick else "Bar hit" if hit else "Jump" if ok else f"{max(0,track['gap'][t])*100:.1f} cm"
            text(im,label,1835,base-155,22,COLD,1)
            text(im,value,1835,base-102,40,RED if hit else MINT if ok else c,1,"BlackItalic")
        self.footer(im,tag,tick)
        if tag!="motion":
            self.cache[tag]=im
        return im

    def make(self,preview):
        if preview:
            frames=[cv.resize(self.frame(i),(560,315),interpolation=cv.INTER_AREA) for i in self.stills]
            assert cv.imwrite(str(ROOT/"logs"/"preview-shift.jpg"),np.vstack([np.hstack(frames[i:i+2]) for i in range(0,len(frames),2)]))
            return
        encode(NAME,len(self.shots),self.frame,self.tones,stills=self.stills,evidence=self.proof)


if __name__=="__main__":
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--preview",action="store_true")
    Shift().make(cmd.parse_args().preview)
