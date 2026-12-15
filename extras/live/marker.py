"""Matched first approach, exact common clock. Only the sensor reading varies."""
import argparse
import csv
import hashlib
import json
import cv2 as cv
import numpy as np
from lens_extra import (AA, COLD, MINT, CHARCOAL, athlete, chip, colors, gold,
                        ink, marque, navy, point, slash, snapshot, turf, typefit as txt, white)
from measure import spec
from practice import OUT, ROOT, environment, sha
from movies_extra import encode, FPS

DECISIONS={"cat":"gauge-check","walk":"slope1"}
READ=(12,40)
GROUND=820


def schedule(dt,begin,rows):
    at=int(rows[1]["cross"])
    assert int(rows[0]["cross"])<=at
    end=max(int(r["landed"]) for r in rows)+round(.06/dt)
    assert 0<begin<at<end and len(rows)==2
    # Hold the exact substep. On either side sample nearest physics
    # substeps from the same origin. No interpolation of the two bodies.
    start=round((at-begin)*dt*4*FPS)
    stop=round((end-at)*dt*4*FPS)
    lead,hang,tail=95,101,154
    count=lead+start
    return ([begin]*lead+[at-round(i/(4*FPS*dt)) for i in range(start,0,-1)]
            +[at]*hang+[at+round(i/(4*FPS*dt)) for i in range(1,stop+1)]
            +[end]*tail),[lead,count,count+hang,count+hang+stop]


def readset(task,key):
    data=OUT/"examples"/DECISIONS[task]
    config=json.loads((data/"plan.json").read_text())
    assert config["complete"] and not config["fast"]
    with (data/"branches.csv").open() as stream:
        by_name={r["branch"]:r for r in csv.DictReader(stream)
                 if int(r["key"])==key and r["task"]==task}
    rows=[by_name["mark"+str(i)] for i in READ]
    assert len({r["pre"] for r in rows})==len({r["source"] for r in rows})==1
    source=rows[0]["source"]
    path,cfg=spec(task,source)
    assert sha(path)==config["weights"][source]
    e=environment(cfg)
    e.reset(options=dict(key=key,height="varied",first=.26,ghost=True))
    qlist,glist=[],[]
    dt=e.model.opt.timestep
    begin=int(rows[0]["decision"])*e.skip
    for cm,r in zip(READ,rows):
        assert int(r["reading_cm"])==cm and int(r["collision"])==0 and r["jump"]==""
        with np.load(data/f"{task}-{key}-{r['branch']}.npz") as z:
            q,v,gap=z["q"],z["v"],z["gap"]
            assert dt==float(z["dt"]) and begin==int(z["appearance"])
            assert float(z["marker"])==float(r["bar"])
            assert hashlib.sha256(q.tobytes()+v.tobytes()).hexdigest()==r["digest"]
            assert hashlib.sha256(q[:begin+1].tobytes()+v[:begin+1].tobytes()).hexdigest()==r["pre"]
            assert gap[int(r["peak_at"])]==float(r["peak_gap"])
            qlist.append(q)
            glist.append(gap)
    assert rows[0]["bar"]==rows[1]["bar"]
    ticks,bounds=schedule(dt,begin,rows)
    assert min(ticks)==begin and max(ticks)<min(map(len,qlist))
    rec=dict(task=task,source=source,key=key,hash=sha(path),marker=True,
             start=begin,branches=rows,dt=dt,ticks=ticks,bounds=bounds,speed=.25)
    return e,rec,qlist,glist


class Marker:
    def __init__(self,task,key):
        self.e,self.rec,self.q,self.gaps=readset(task,key)
        self.task=task
        self.scale=382 if task=="cat" else 301
        self.rows=self.rec["branches"]
        self.ticks=self.rec["ticks"]
        self.lead,self.pause,self.go,self.stop=self.rec["bounds"]
        self.track=float(self.rows[0]["bar"])
        self.dt=float(self.rec["dt"])
        self.cache={}

    def frame(self,k):
        j=self.ticks[k]
        intro=k<self.lead
        freeze=self.pause<=k<self.go
        final=k>=self.stop
        if (intro or freeze or final) and j in self.cache:
            return self.cache[j]
        s=self.scale
        # One common world origin preserves the difference in forward speed.
        mid=sum(q[j,0]-self.e.x0 for q in self.q)/2
        initial=sum(q[self.rec["start"],0]-self.e.x0 for q in self.q)/2
        u=np.clip((mid-initial)/(self.track-initial),0,1)
        world=702+248*u-s*mid
        anchor=round(world+self.track*s)
        im=turf(0,anchor,s,GROUND)
        if -10<=anchor<1930:
            for y in range(GROUND-51,GROUND,5):
                cv.line(im,(anchor,y),(anchor,y+2),navy,4,AA)
            for y in range(GROUND-round(.79*s),GROUND,25):
                cv.line(im,(anchor,y),(anchor,y+13),navy,8,AA)
                cv.line(im,(anchor,y),(anchor,y+13),gold,4,AA)
            cv.line(im,(anchor-22,GROUND+4),(anchor+22,GROUND+4),gold,6,AA)
            chip(im,"MARK",anchor-71,GROUND+30,142,gold,navy,23)
        edges=[]
        for n in range(2):
            q=self.q[n]
            x=world+(q[j,0]-self.e.x0)*s
            pose=snapshot(self.e.model,self.e.view,self.e.ids,q[j],self.e.x0)
            p=pose*[s,-s]+[world,GROUND]
            # Keep the two readings equally bright except where the shapes
            # overlap. Both are replays of one policy.
            layer=im.copy()
            athlete(layer,self.task,p,colors[n],s,GROUND,x,j*self.dt)
            if n:
                def changed(a,b):
                    return cv.threshold(cv.cvtColor(cv.absdiff(a,b),cv.COLOR_BGR2GRAY),
                                        0,255,cv.THRESH_BINARY)[1]
                mask=cv.bitwise_and(changed(im,scene),changed(layer,im))
                cv.copyTo(cv.addWeighted(layer,.62,im,.38,0),mask,layer)
            else:
                scene=im
            im=layer
            edges.append((float(p[:,:,0].min()),float(p[:,:,0].max())))
        label="CAT" if self.task=="cat" else "BIPED"
        marque(im,"TAKE THE BAR AWAY",subtitle="THE HEIGHT TEST    /    "+label,length=762)
        chip(im,"ONE POLICY    /    TWO REPLAYS",803,26,495,gold,navy,24)
        tag="SENSOR ON" if intro else "SAME INSTANT" if freeze else "PEAKS" if final else "¼ SPEED"
        slash(im,1389,-2,594,95,navy,33)
        txt(im,tag+("" if final else f"    /    {j*self.dt:.3f} s"),1657,46,30,white,.5,"BlackItalic",463)
        gaps=[max(0.,gap[j]) for gap in self.gaps]
        if final:
            gaps=[float(r["peak_gap"]) for r in self.rows]
        if freeze:
            a=min(e[0] for e in edges)-93
            b=max(e[1] for e in edges)+93
            for i,x in enumerate([round(a),round(b)]):
                y=round(GROUND-gaps[i]*s)
                c=colors[i]
                cv.line(im,(x,GROUND),(x,y),navy,8,AA)
                cv.line(im,(x,GROUND),(x,y),c,4,AA)
                for h in (GROUND,y):
                    cv.line(im,(x-13,h),(x+13,h),navy,8,AA)
                    cv.line(im,(x-13,h),(x+13,h),c,4,AA)
                for dx in range(24,126,16):
                    d=1-2*i
                    cv.line(im,(x+d*dx,y),(x+d*(dx+8),y),c,3,AA)
        # Keep the two colour keys visible even at exact overlap.
        for i,cm in enumerate(READ):
            c=colors[i]
            x=-53 if i==0 else 1460
            cx=213 if i==0 else 1707
            slash(im,x,155,513,104,navy,38)
            slash(im,x,155,513,7,c,4)
            txt(im,f"Reads {cm} cm",cx,207,46,c,.5,"BlackItalic")
        if intro:
            slash(im,536,132,848,125,navy,38)
            txt(im,"No hurdle to push against",960,175,40,white,.5,"BlackItalic")
            txt(im,"Only the reported height changes.",960,225,27,COLD,.5,"Heavy")
        if final:
            slash(im,525,131,870,133,navy,42)
            diff=100*(gaps[1]-gaps[0])
            txt(im,f"{diff:+.1f} cm",960,174,57,MINT,.5,"BlackItalic")
            txt(im,"Difference in peak gaps near the mark",960,232,29,white,.5,"Heavy")
        for i,gap in enumerate(gaps):
            x=212 if i==0 else 1708
            txt(im,("PEAK" if final else "FLOOR GAP")+"    /    "+str(READ[i])+" CM CUE",
                x,965,21,white,.5,"Black",382)
            txt(im,f"{100*gap:.1f} cm",x,1023,49,colors[i],.5,"BlackItalic")
        if intro:
            lines=["The two recordings start in exactly the same state.","Will the athlete jump even on a flat track?"]
        elif freeze:
            lines=["The 40 cm replay reaches the mark.","Both poses are frozen at the same instant."]
        elif final:
            lines=["Each peak is measured within one metre of the mark.","This test measures the response. Neither replay scores a jump."]
        else:
            lines=["Watch the distance from the lowest body part to the ground.",
                   "Both replays run on the same clock. The dashed line is a marker."]
        txt(im,lines[0],960,978,30,white,.5,"Black",1040)
        txt(im,lines[1],960,1025,26,COLD,.5,"Heavy",1040)
        if intro or freeze or final:
            self.cache[j]=im
        return im

    def make(self,preview):
        name="marker-"+self.task
        stills=(0,self.lead+(self.pause-self.lead)*2//3,self.pause,
                self.go+round(.09*4*FPS),self.stop-1,self.stop+10)
        if preview:
            shots=[cv.resize(self.frame(i),(640,360),interpolation=cv.INTER_AREA) for i in stills]
            cv.imwrite(str(ROOT/"logs"/("preview-"+name+".jpg")),
                       np.vstack([np.hstack(shots[i:i+3]) for i in (0,3)]),[cv.IMWRITE_JPEG_QUALITY,96])
            cv.imwrite(str(ROOT/"logs"/(name+"-pause.jpg")),self.frame(self.pause))
        else:
            beats=[(0,"intro"),(self.lead,"go"),(self.pause,1),(self.stop,"end")]
            encode(name,len(self.ticks),self.frame,beats,stills=stills,evidence=self.rec)
        self.e.close()


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--preview",action="store_true")
    a.add_argument("tasks",nargs="+",choices=list(DECISIONS))
    opts=a.parse_args()
    for t in opts.tasks:
        Marker(t,81001).make(opts.preview)
