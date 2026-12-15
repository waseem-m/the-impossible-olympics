"""Selected full-episode hurdle sequence. Show all attempts, including contacts."""
import argparse
from pathlib import Path
import csv
import cv2 as cv
import numpy as np
from practice import ROOT,OUT
from measure import spec,trial
from geometry import audit
from extra_meet import Ticket,Lane,plain,entrant
from lens_extra import flight_image,chip,board,slash,navy,gold,white,MINT,RED,COLD,colors,typefit,AA
from movies_extra import encode,FPS


def cut(args):
    t=Ticket(args.event,key=args.key,height=args.height)
    lane=Lane(t,entrant("Trackside","Development",t.task,args.source),2)
    while not lane.done:
        lane.sample(0)
    q=np.asarray(lane.q)
    row,details=trial(*spec(t.task,args.source),t.key,t.event,args.height)
    assert row["digest"]==lane.info["digest"] and plain(details)==lane.detail
    checks=plain(audit(args.out,t.task,q,lane.detail))
    with (OUT/"selection"/args.selection/"starts.csv").open() as fh:
        comparable=[z for z in csv.DictReader(fh) if z["level"]==args.height and z["source"]==args.source]
    assert comparable and any(int(z["key"])==args.key and z["digest"]==row["digest"] for z in comparable)
    n=len(comparable)
    finished=sum(int(z["finish"]) for z in comparable)
    mean=sum(int(z["jumps"]) for z in comparable)/n
    poses=np.array([lane.pose(j) for j in range(len(q))])
    track=q[:,0]-lane.x0
    s=232 if lane.cat else 223
    floor=(poses[:,:,:,1].min(axis=-1)-lane.e.radii).min(axis=1)
    timing=[]
    beats=[(0,"intro")]
    stills=[]
    indices=[]
    for i,b in enumerate(details):
        if max(b["cross"],b["hit"])<0:
            continue
        mid=b["hit"] if b["hit"]>=0 else (int(checks[i]["tick"]) if b["jump"] else b["cross"])
        first=max(0,mid-round(.57/lane.dt))
        end=min(len(q)-1,max(mid+round(.58/lane.dt),b["check"]+3))
        if i:
            beats.append((len(timing),"tick"))
        for k in range(round((mid-first)*lane.dt*4*FPS)):
            timing.append((i,first+round(k/(4*FPS*lane.dt)),"run"))
        beats.append((len(timing),1 if b["jump"] else 3))
        indices.append(i)
        stills.extend([len(timing),len(timing)+34])
        timing.extend([(i,mid,"hold")]*63)
        for k in range(round((end-mid)*lane.dt*4*FPS)):
            timing.append((i,mid+round(k/(4*FPS*lane.dt)),"run"))
        timing.extend([(i,end,"review")]*35)
        stills.append(len(timing)-1)
    beats.append((len(timing),"end"))
    stills.append(len(timing)+45)
    timing.extend([(*timing[-1][:2],"end")]*166)
    cache={}
    def shot(frame):
        i,j,mode=timing[frame]
        if mode!="run" and (i,mode) in cache:
            return cache[i,mode]
        b=details[i]
        height=round(100*b["height"])
        x=960-(track[j]-b["x"])*140
        tag="¼ SPEED" if mode=="run" else "FREEZE"
        im=flight_image(t.task,poses,track,lane.dt,b,j,"Biped" if not lane.cat else "Cat",colors[2],
                        f"{tag}     /     {t.key}",heading="EVERY ATTEMPT",origin=x)
        chip(im,"SELECTED DEVELOPMENT RUN",910,23,497,gold,navy,24)
        if mode=="hold":
            where=(round(x),824-round(s*b["height"]))
            tint=RED if b["hit"]>=0 else MINT
            cv.circle(im,where,42,navy,8,AA)
            cv.circle(im,where,42,tint,5,AA)
            tag="FIRST CONTACT" if b["hit"]>=0 else "CLOSEST APPROACH"
            chip(im,tag,1220,507,420,tint,navy,27)
        if mode=="run" or mode=="hold":
            im[928:]=navy
            board(im,f"{height} cm","HURDLE",70,gold)
            board(im,f"{b['x']:.0f} m","POSITION",516)
            if mode=="hold":
                gap=checks[i]["min_gap_m"]
                board(im,"Contact" if b["hit"]>=0 else f"{1000*gap:.1f} mm","GAP TO BARRIER",956,
                      RED if b["hit"]>=0 else MINT)
            else:
                board(im,f"{max(0.,100*floor[j]):.0f} cm","FLOOR GAP NOW",956)
            won=sum(details[n]["jump"] for n in range(i))
            board(im,f"{won} jump"+("" if won==1 else "s"),"PREVIOUS BARS",1428,MINT)
        if mode=="review":
            text=(f"Bar {i+1}     /     {height} cm     /     Verified jump" if b["jump"] else
                  f"Bar {i+1}     /     {height} cm     /     Contact" if b["hit"]>=0 else "No verified jump")
            chip(im,text,545,207,785,MINT if b["jump"] else RED,navy,29)
        if mode=="end":
            slash(im,269,193,1382,310,navy,88)
            chip(im,f"{row['jumps']} VERIFIED JUMPS     /     {row['hits']} HIT{'S' if row['hits']!=1 else ''}     /     {row['metres']:.2f} m",489,236,942,gold,navy,33)
            typefit(im,f"Reached 20 s in {finished} of {n} starts",960,346,52,white,.5,"BlackItalic",1180)
            typefit(im,f"Same checkpoint, {args.height} course. Average of {mean:.3f} jumps per race.",
                    960,426,30,COLD,.5,"Heavy",1170)
        if mode!="run":
            cache[i,mode]=im
        return im
    if args.preview:
        keys=[stills[3*i] for i in range(len(indices))]+[stills[-2],stills[-1]]
        w=3
        frames=[cv.resize(shot(k),(500,281),interpolation=cv.INTER_AREA) for k in keys]
        while len(frames)%w:
            frames.append(frames[-1])
        assert cv.imwrite(str(ROOT/"logs"/("preview-"+args.out+".jpg")),
                          np.vstack([np.hstack(frames[k:k+w]) for k in range(0,len(frames),w)]))
    else:
        encode(args.out,len(timing),shot,beats,stills=stills,evidence=dict(source=args.source,hash=lane.row["sha256"],
               selected=True,selection=args.selection,comparison=dict(n=n,finish=finished,mean=mean),
               result=lane.info,bars=lane.detail,geometry=checks,ticket=vars(t),timing=timing))
    lane.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--event",choices=("cat","walk"),default="walk")
    p.add_argument("--source",default="timing/margin/256")
    p.add_argument("--key",type=int,default=91004)
    p.add_argument("--selection",default="walk1")
    p.add_argument("--height",default="high")
    p.add_argument("--out",default="shorter-bar")
    p.add_argument("--preview",action="store_true")
    cut(p.parse_args())
