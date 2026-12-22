"""Two announcements, two divergent races. Render only verified 2 ms samples."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
import json
from pathlib import Path

import cv2 as cv
import mujoco as mj
import numpy as np

from academy.projection import poses
from academy.cinema import fade
from art27 import ink,poly
from lens_extra import (
    AA, COLD, MINT, RED, athlete, chip, colors, gold, marque, navy, slash, typefit as text, white,
)
from meet import capsules
from track import layers,tile
from rival import production,show,track

LAP = 10000
PALETTE = (colors[1],colors[0])
BLUE = ink("102c50")
FROST = ink("d5e8ff")
FLOOR = (586,870)
TITLE = "THE TIMING TRAP"


def ease(v):
    x = min(1.,max(0.,v))
    return x*x*(3-2*x)


def samples(d,r,key,rows):
    e,_ = track.lane(r)
    e.reset(options=dict(key=key,event="earth"))
    m = e.model
    obj = mj.MjData(m)
    lanes = []
    with np.load(d/f"{r}-{key}.npz",allow_pickle=False) as z:
        for key,row in zip(("clock","actor"),rows,strict=True):
            q = z[key]
            assert sha256(q.tobytes()).hexdigest()==row["poses"]
            assert sha256(q[4::4].tobytes()).hexdigest()==row["trace"]
            assert len(q)==int(row["steps"])*4+1 and np.isfinite(q).all()
            p = poses(q)
            for t in np.unique(np.r_[np.arange(0,len(q),59),len(q)-1]):
                obj.qpos[:] = q[t]
                mj.mj_fwdPosition(m,obj)
                native = capsules(m,obj,e.ids,[0,2],[0.,0.])
                np.testing.assert_allclose(native,p[t],atol=1e-10,rtol=0.)
            p[:,:,:,0] -= q[0,0]
            x = q[:,0]-q[0,0]
            start = int(track.TIMES[int(row["index"])])*4
            assert abs(x[-1]-float(row["metres"]))<1e-10
            lanes.append((p,x,start))
    a,b = lanes
    through = min(len(a[0]),len(b[0]),min(a[2],b[2])+1)
    np.testing.assert_array_equal(a[0][:through],b[0][:through])
    return lanes


def camera(t,lanes):
    """Open at 40 m. Move in for the signals, then widen around both positions."""
    values = [x[min(t,len(x)-1)] for p,x,_ in lanes]
    lo,hi = min(values),max(values)
    start = min(z[2] for z in lanes)
    k = ease((t-max(250,start-1100))/850.)
    close = min(116.,1260./max(1.,hi-lo))
    if hi>27:
        k = 1.
    scale = (1-k)*48+k*close
    centre = (lo+hi)/2
    off = (1-k)*351.+k*(1060.-centre*scale)
    return scale,off


def course(t,scale,origin,night):
    im = np.empty((1080,1920,3),np.uint8)
    im[:]=navy
    sky,wall,ground = layers(3 if night else 0)
    cam = (351.-origin)/scale
    tile(im[:272],sky[68:],22+cam*.5)
    tile(im[272:328],wall,cam*9.5)
    rate = 106./scale
    mat = np.array([[rate,0,(-origin*rate)%ground.shape[1]],
                    [0,ground.shape[0]/576.,0]],np.float32)
    cv.warpAffine(ground,mat,(1920,576),dst=im[328:904],
                  flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP,borderMode=cv.BORDER_WRAP)
    for b in (329,616,902):
        cv.line(im,(0,b),(1919,b),FROST,4,AA)
    for m in range(int(-origin/scale)-1,int((1920-origin)/scale)+2):
        x = int(round(origin+m*scale))
        if m<0 or not 0<=x<1920:
            continue
        if m==0:
            cv.line(im,(x,331),(x-6,904),white,6,AA)
        for b in FLOOR:
            z = (14 if m%5==0 else 7)
            cv.line(im,(x,b+12),(x-2,b+12+z),FROST,(3 if m%5==0 else 2),AA)
        if m%5==0 and 342<x<1865:
            text(im,("START" if m==0 else f"{m} m"),x,359,21,FROST,.5,"BlackItalic")
    return im


def status(t,x,start):
    if t>=len(x)-1:
        return ("FALL",RED) if len(x)<=LAP else ("FINISH",MINT)
    if t<start:
        return "WAITING",white
    if t<start+1000:
        return f"ALERT   {(start+1000-t)/500:.1f} s",gold
    if t<start+4500:
        return "LEFT   35%",gold
    return "RESTORED",MINT


def strip(im,x,y,t,when,stop,tint,label):
    text(im,label,x,y,24,tint,0,"BlackItalic",193)
    left,w = x+210,1304
    def coord(tick):
        return round(left+tick/LAP*w)
    def segment(a,b,c):
        cv.rectangle(im,(coord(a),y-9),(coord(b),y+9),c,-1)
    segment(0,LAP,BLUE)
    segment(0,min(t,stop),tint)
    if t>=when and when<stop:
        segment(when,when+1000,gold)
        segment(when+1000,when+4500,RED)
        text(im,f"{when/500:.1f} s",x+1695,y,30,tint,1.,"BlackItalic",155)
    else:
        text(im,"—",x+1695,y,24,FROST,1.)
    if t>=stop and stop<LAP:
        segment(stop,LAP,BLUE)
        for dy in (-1,1):
            cv.line(im,(coord(stop)-7,y-10*dy),(coord(stop)+7,y+10*dy),white,4,AA)
    h = coord(t)
    cv.line(im,(h,y-15),(h,y+15),white,4,AA)


def projection(im,lanes,t,scale,origin,labels=("Practice clock","PPO rival")):
    for j,(p,x,signal) in enumerate(lanes):
        base = FLOOR[j]
        current = min(t,len(x)-1)
        tint = PALETTE[j]
        root = x[current]*scale+origin
        assert 310<root<1870,(j,root,t)
        active = signal+1000<=current<signal+4500
        points = p[current]*[scale,-scale]+[origin,base]
        athlete(im,"walk",points,tint,scale,base,root,current/500.,active)
        name,accent = status(t,x,signal)
        slash(im,-45,base-192,340,168,navy,27)
        slash(im,-45,base-192,340,7,tint,1)
        text(im,labels[j],24,base-157,27,tint,0,"BlackItalic",227)
        text(im,f"{x[current]:.2f} m",24,base-104,42,white,0,"BlackItalic",221)
        text(im,name,24,base-56,23,accent,0,"Black",222)
        if t>=len(x)-1 and len(x)-1<LAP:
            cv.line(im,(round(root),base+3),(round(root),base+24),RED,5,AA)
        elif active:
            cx = int(root)
            cy = min(int(points[:,:,1].min())-37,base-97)
            poly(im,[(cx+6,cy-13),(cx-8,cy+2),(cx,cy+2),(cx-3,cy+14),
                     (cx+11,cy-4),(cx+3,cy-4)],gold)
        strip(im,111,990+j*49,t,signal,len(x)-1,tint,labels[j])
    text(im,"ANNOUNCEMENT",111,943,18,COLD,face="Black")
    for x,tone,caption in ((320,gold,"2 s warning"),(583,RED,"7 s weak drive"),(914,white,"Race clock")):
        cv.rectangle(im,(x,936),(x+24,949),tone,-1)
        text(im,caption,x+36,943,21,white,face="Bold")
    text(im,"20 s",1625,943,20,COLD,1.)
    text(im,"CALL",1806,943,18,COLD,1.)


def timeline(lanes):
    event = min(x[2] for x in lanes)
    stop = min(len(x[1])-1 for x in lanes)
    assert stop<LAP
    first = max(0,event-1050)
    slow = stop-550
    items = []
    for begin,end,step in ((0,first,20),(first,slow,10),(slow,stop+100,5),
                           (stop+100,stop+600,10),(stop+600,LAP,20)):
        assert begin<=end
        items.extend((k,step) for k in range(begin,end,step))
    return items+[(LAP,10)]


class RivalFilm:
    name = "The_Timing_Trap"

    def __init__(self,folder):
        cast = json.loads((folder/"cast.json").read_text())
        assert cast["source"]==track.sha(track.BASE/"SHOW.md")
        assert cast["program"]==track.sha(Path(show.__file__))
        assert cast["examples"]==track.sha(folder/"examples.csv")
        with (folder/"examples.csv").open() as f:
            all_rows = list(csv.DictReader(f))
        assert cast["cast"]==show.selected(all_rows)
        self.evidence = dict(rules=cast,showcase=[])
        self.parts = []
        self.beats = [(0,"intro")]
        self.stills = [47]
        self.background = fade(course(0,64,0,True))
        for runner in ("leg","all"):
            key = cast["cast"][runner]["key"]
            rows = [r for r in all_rows if r["runner"]==runner and int(r["key"])==key]
            assert [r["method"] for r in rows]==["clock","PPO"]
            lanes = samples(folder,runner,key,rows)
            self.evidence["showcase"].append(rows)
            block = timeline(lanes)
            for t,_ in block:
                scale,origin = camera(t,lanes)
                assert all(310<x[min(t,len(x)-1)]*scale+origin<1870 for _,x,_ in lanes)
            intro = 205 if runner=="leg" else 145
            start = 0 if not self.parts else self.parts[-1]["end"]
            first = start+intro
            last = first+len(block)
            end = last+118
            self.parts.append(dict(runner=runner,who=track.entrant(runner)["name"],key=key,
                                   rows=rows,lanes=lanes,block=block,first=first,last=last,end=end))
            self.beats.append((first,"go"))
            for _,x,s in lanes:
                for trigger,sfx in [(s,"tick"),(s+1000,2),(len(x)-1,3)]:
                    if trigger<LAP and trigger<=len(x)-1:
                        beat = next(i for i,(k,_) in enumerate(block) if k>=trigger)
                        self.beats.append((first+beat,sfx))
            self.stills.extend([first+24,first+next(i for i,(k,q) in enumerate(block) if q==5)+65,last+57])
        self.outro = self.parts[-1]["end"]
        self.beats.append((self.outro,"end"))
        self.beats.sort(key=lambda p:p[0])
        self.stills.append(self.outro+139)
        self.total = self.outro+285

    def intro(self,second):
        im = self.background.copy()
        chip(im,"SELECTED EXAMPLES    /    DEVELOPMENT",74,61,690,gold,navy,26)
        headline = "Same rival. Different runner." if second else "Can you time a stumble?"
        text(im,headline,90,220,86,white,0,"BlackItalic",1750)
        text(im,("Switch trained under several kinds of changing physics." if second else
                 "Two copies of Relay. The rival scores by cutting distance."),92,345,46,COLD,0,"Bold",1720)
        for j,(heading,body) in enumerate((("Practice clock","One fixed time chosen on earlier races."),
                                          ("PPO rival","Reads the runner and can wait or call."))):
            y = 448+j*164
            slash(im,75,y,1772,142,navy,42)
            slash(im,75,y,53,142,PALETTE[j],42)
            text(im,heading,155,y+72,42,PALETTE[j],face="BlackItalic",width=395)
            text(im,body,639,y+72,39,white,face="Bold",width=1110)
        text(im,"At the call     /     2 seconds of warning, then 7 seconds at 35% left drive.",
             95,844,36,gold,width=1720)
        text(im,("Will the same tactic transfer?" if second else "Which call will hurt more?"),
             960,1011,43,white,.5,"BlackItalic")
        return im

    def result(self):
        im = self.background.copy()
        chip(im,"TIMING TRIAL    /    12 EXHIBITION STARTS EACH",72,59,844,gold,navy,26)
        text(im,"Did the tactic transfer?",90,201,82,white,face="BlackItalic")
        text(im,"Times the PPO rival held the runner to fewer metres than the practice clock",
             94,322,39,COLD,face="Bold",width=1730)
        for k,p in enumerate(self.parts):
            y = 475+k*211
            total = self.evidence["rules"]["cast"][p["runner"]]
            text(im,p["who"],96,y,48,white,face="BlackItalic")
            for j in range(12):
                color = MINT if j<total["won"] else COLD if j<12-total["lost"] else RED
                slash(im,397+86*j,y-31,85,62,color,18)
            text(im,f'{total["won"]} / 12',1813,y,60,white,1,"BlackItalic")
            longer = "longer run" if total["lost"]==1 else "longer runs"
            text(im,f'{total["tied"]} tied     /     {total["lost"]} {longer}',
                 398,y+76,29,FROST,face="Bold")
        text(im,"One trained rival    /    two selected examples    /    full study reported separately",
             960,1011,31,FROST,.5,"Bold",1730)
        return im

    def frame(self,i):
        if i>=self.outro:
            return self.result()
        p = self.parts[int(i>=self.parts[0]["end"])]
        if i<p["first"]:
            return self.intro(p["runner"]=="all")
        t,q = p["block"][min(i,p["last"]-1)-p["first"]]
        scale,off = camera(t,p["lanes"])
        im = course(t,scale,off,p["runner"]=="all")
        projection(im,p["lanes"],t,scale,off)
        speed = {20:"2×",10:"1×",5:"½×"}[q]
        marque(im,p["who"].upper()+"    /    "+TITLE,"THE IMPOSSIBLE OLYMPICS",810)
        chip(im,f'SELECTED START    /    {p["key"]}',863,33,538,white,navy,24)
        slash(im,1439,0,530,111,navy,52)
        text(im,speed if i<p["last"] else "FINAL",1535,58,28,gold,width=114)
        text(im,f"{t/500:.2f} s",1870,55,46,white,1.,"BlackItalic",234)
        if i>=p["last"]:
            delta = self.evidence["rules"]["cast"][p["runner"]]["difference"]
            message = f'With the PPO rival, {p["who"]} ran {abs(delta):.2f} m '+("less" if delta>0 else "farther")
        elif q==5:
            message = "Slow motion    /    Watch the left leg"
        elif t<min(z[2] for z in p["lanes"]):
            message = "Same start. The rival is watching."
        elif t<min(len(z[1])-1 for z in p["lanes"]):
            message = "The left leg loses power two seconds after the call."
        else:
            message = "Fallen runners keep the distance they reached."
        slash(im,305,160,1310,69,navy,27)
        text(im,message,960,194,33,white,.5,"BlackItalic",1190)
        return im


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--cast",type=Path,default=track.OUT/"cast")
    p.add_argument("--preview",action="store_true")
    p.add_argument("--gpu",action="store_true")
    p.add_argument("--copy",type=Path)
    p.add_argument("--verify",action="store_true")
    args = p.parse_args()
    film = RivalFilm(args.cast)
    if args.verify:
        production.verify_film(film,args.folder)
    elif args.copy:
        production.compressed(film,args.folder,args.copy,args.gpu)
    else:
        production.make(film,args.folder,args.gpu,args.preview)
