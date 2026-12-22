"""Re-run selected games, then reveal the outcomes of all choices in hindsight."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import cv2 as cv
import mujoco as mj
import numpy as np

from choices import tape
from rival import film as stage, production
from rival.film import (
    AA, COLD, FROST, LAP, MINT, PALETTE, RED, chip, ease, gold, marque, navy, slash, text, white,
)

NAMES = ("PPO parent","Feedback")
BARS = stage.ink("5685ad")
CLOCK = tape.t.TIMES/tape.t.HZ
TICK = 500


def recorded(k,rows):
    """Check pose digests, measured distances and the native geometry on both replays."""
    t = tape.t
    e,_ = t.lane(tape.RUNNER)
    e.reset(options=dict(key=k,event="earth"))
    obj = mj.MjData(e.model)
    lanes = []
    for method in tape.METHODS[:2]:
        actual = rows[k,method]
        j = int(actual["index"])
        values,_,_,proof,q = t.simulate(tape.RUNNER,k,j,True)
        assert proof==actual["trace"]==sha256(q[4::4].tobytes()).hexdigest()
        assert values[0]==float(actual["metres"]) and values[1]==int(actual["survive"])
        assert len(q)==int(actual["steps"])*4+1 and np.isfinite(q).all()
        body = stage.poses(q)
        for tick in np.unique(np.r_[np.arange(0,len(q),79),len(q)-1]):
            obj.qpos[:] = q[tick]
            mj.mj_fwdPosition(e.model,obj)
            native = stage.capsules(e.model,obj,e.ids,[0,2],[0.,0.])
            np.testing.assert_allclose(native,body[tick],atol=1e-10,rtol=0.)
        body[:,:,:,0] -= q[0,0]
        x = q[:,0]-q[0,0]
        assert abs(x[-1]-values[0])<1e-10
        lanes.append((body,x,int(t.TIMES[j])*4))
    end = min(min(len(x),warn+1) for _,x,warn in lanes)
    np.testing.assert_array_equal(lanes[0][0][:end],lanes[1][0][:end])
    return lanes


def timeline(lanes):
    """Accelerate routine running. Slow down through the first fall or restoration."""
    signal = min(lane[2] for lane in lanes)
    first = min(len(x)-1 for _,x,_ in lanes)
    focus = first if first<LAP else signal+4500
    stops = sorted(set([0,max(0,signal-350),max(0,focus-475),min(LAP,focus+120),LAP]))
    frames = []
    for a,b in zip(stops,stops[1:]):
        step = 5 if focus-475<=a<focus+120 else 10 if signal-350<=a<signal+1200 else 20
        frames.extend((i,step) for i in range(a,b,step))
    return frames+[(LAP,10)]


def lens(lanes,t):
    """One coordinate transform for the two lanes. No discrete changes of camera mode."""
    lead = min(1500,max(430,min(v[2] for v in lanes)-750))
    blend = ease((t-lead)/825.)
    x = [a[min(t,len(a)-1)] for _,a,_ in lanes]
    width = abs(x[0]-x[1])
    # Soft maximum keeps the zoom continuous as the lanes separate.
    close = 112./(1+(width*112/1240)**8)**(1/8)
    scale = (1-blend)*48.+blend*close
    offset = 351*(1-blend)+blend*(1050.-sum(x)*scale/2)
    assert all(310<item*scale+offset<1865 for item in x)
    return scale,offset


def effect(delta):
    if abs(delta)<1e-8:
        return "Both rivals left Relay the same distance."
    return f'Relay ran {abs(delta):.2f} m '+("less" if delta>0 else "farther")+" against Feedback."


class WhatIf:
    name = "The_Rival_Rewinds"

    def __init__(self):
        doc,bank,rows = tape.verify()
        self.difference = np.asarray([float(rows[k,"parent"]["metres"])-float(rows[k,"reached"]["metres"])
                                      for k in tape.STARTS])
        self.evidence = dict(cast=doc["keys"],branches=doc["files"],advantage=self.difference.tolist(),
                             program=tape.c.sha(Path(__file__)),example=[])
        self.beats = [(0,"intro")]
        self.stills = [86]
        self.bg = stage.fade(stage.course(0,64,0,True))
        self.races = []
        position = 0
        for n,k in enumerate(doc["keys"]):
            lanes = recorded(k,rows)
            frames = timeline(lanes)
            for t,_ in frames:
                lens(lanes,t)
            live = [rows[k,m] for m in tape.METHODS]
            self.evidence["example"].append(live)
            first = position+(135 if n else 290)
            stop = first+len(frames)
            graph = stop+105
            end = graph+293
            distances = bank.outcomes[k-tape.STARTS.start,:,0]
            self.races.append(dict(first=first,key=k,stop=stop,graph=graph,end=end,frames=frames,lanes=lanes,
                                   delta=self.difference[k-tape.STARTS.start],live=live,values=distances))
            self.beats.extend([(first,"go"),(graph,"tick")])
            for _,x,s in lanes:
                for cue,kind in [(s,"tick"),(s+1000,2),(len(x)-1,3)]:
                    if cue<LAP and cue<len(x):
                        self.beats.append((first+next(i for i,(t,_) in enumerate(frames) if t>=cue),kind))
            slow = next(i for i,(_,pace) in enumerate(frames) if pace==5)
            self.stills.extend([first+slow+61,stop+29,graph+172])
            position = end
        self.outro = position
        self.stills.append(position+201)
        self.total = position+332
        self.beats.append((position,"end"))
        self.beats = sorted(set(self.beats),key=lambda v:v[0])

    def intro(self,n):
        im = self.bg.copy()
        chip(im,"THE RIVAL REWINDS   /   SELECTED EXHIBITION",77,65,868,gold,navy,26)
        title = "What if I had waited?" if n==0 else "Try that on a different stride."
        text(im,title,95,219,86,white,face="BlackItalic",width=1725)
        text(im,"One runner. Two rivals. Their aim is to make Relay cover fewer metres.",
             96,350,41,FROST,face="Bold",width=1720)
        for i,explain in enumerate(("Learned from its own choices in practice.",
                                    "Replayed practice to study all 21 possible calls.")):
            y = 444+i*162
            slash(im,72,y,1782,138,navy,43)
            slash(im,72,y,57,138,PALETTE[i],43)
            text(im,NAMES[i],162,y+70,45,PALETTE[i],face="BlackItalic")
            text(im,explain,574,y+70,37,white,face="Bold",width=1178)
        text(im,"A call gives 2 seconds of warning, then 7 seconds at 35% left drive.",
             99,840,38,gold,face="Bold",width=1700)
        text(im,"Can a rival use hindsight without seeing the future?",960,997,44,white,.5,"BlackItalic",1740)
        return im

    def reveal(self,r,step):
        im = self.bg.copy()
        chip(im,f'ALL 21 ALTERNATIVES    /    START {r["key"]}',74,58,788,gold,navy,26)
        text(im,"When should the rival have called?",87,194,66,white,face="BlackItalic",width=1740)
        text(im,"Distance in metres    /    Shorter bars help the rival",92,291,34,FROST,face="Bold")
        values = r["values"]
        top = max(10,10*int(np.ceil(values.max()/10)))
        best = int(np.argmin(values))
        picked = [int(row["index"]) for row in r["live"][:2]]
        for level in range(0,top+1,10 if top<=50 else 20):
            y = 746-round(level*376/top)
            cv.line(im,(135,y),(1846,y),stage.BLUE,3,AA)
            text(im,str(level),114,y,24,COLD,1.,"Bold")
        for j,metres in enumerate(values):
            x = 178+81*j
            show = ease((step-2*j)/24)
            y = 746-round(metres*376/top*show)
            tint = PALETTE[picked.index(j)] if j in picked else BARS
            if y<746:
                cv.rectangle(im,(x-26,y),(x+26,746),tint,-1)
            if j==best and step>53:
                cv.rectangle(im,(x-32,y-6),(x+32,750),gold,4,AA)
                cv.fillConvexPoly(im,np.array(((x-15,y-37),(x+15,y-37),(x,y-16)),np.int32),gold,AA)
            text(im,f"{CLOCK[j]:.1f}",x,782,24,white if j in picked or j==best else COLD,.5,"Bold")
        text(im,"Call time in seconds",960,832,27,FROST,.5,"Bold")
        for i,(name,j,c) in enumerate(zip((*NAMES,"Best in hindsight"),(*picked,best),(*PALETTE,gold),strict=True)):
            x = 87+i*608
            slash(im,x,888,568,145,navy,31)
            text(im,name,x+54,924,27,c,face="BlackItalic")
            text(im,f"{CLOCK[j]:.1f} s    /    {values[j]:.2f} m",x+55,981,37,white,face="BlackItalic")
        return im

    def recap(self,i):
        im = self.bg.copy()
        chip(im,"ALL 24 ILLUSTRATIONS    /    ONE TRAINED PAIR",74,61,895,gold,navy,26)
        text(im,"Did replay always help?",88,210,76,white,face="BlackItalic",width=1725)
        text(im,"Metres cut by Feedback compared with the PPO parent",91,318,39,FROST,face="Bold")
        d = self.difference
        top = max(1.,np.abs(d).max())
        cv.line(im,(90,582),(1832,582),COLD,2,AA)
        for j,v in enumerate(d):
            x = 134+j*75
            tone = MINT if v>0 else RED if v<0 else COLD
            y = 582-int(v/top*180*ease((i-j*2)/19))
            cv.rectangle(im,(x-23,min(580,y)),(x+23,max(y,584)),tone,-1)
            if j+tape.STARTS.start in self.evidence["cast"]:
                cv.rectangle(im,(x-28,min(580,y)-5),(x+28,max(584,y)+5),gold,3,AA)
        for n,(v,title,c) in enumerate(((sum(d>0),"shorter",MINT),(sum(d==0),"tied",FROST),(sum(d<0),"longer",RED))):
            text(im,f"{v}  {title}",394+560*n,845,49,c,.5,"BlackItalic",511)
        text(im,"Each bar is a start. Gold marks the two examples chosen for this film.",
             960,944,32,white,.5,"Bold")
        text(im,"Use the independent 12-pair experiment to judge improvement.",960,1010,31,FROST,.5,"Bold")
        return im

    def frame(self,i):
        if i>=self.outro:
            return self.recap(i-self.outro)
        n = int(i>=self.races[0]["end"])
        r = self.races[n]
        if i<r["first"]:
            return self.intro(n)
        if i>=r["graph"]:
            return self.reveal(r,i-r["graph"])
        lanes = r["lanes"]
        t,speed = r["frames"][min(i,r["stop"]-1)-r["first"]]
        scale,offset = lens(lanes,t)
        im = stage.course(t,scale,offset,n==1)
        stage.projection(im,lanes,t,scale,offset,NAMES)
        marque(im,"RELAY   /   THE RIVAL REWINDS","THE IMPOSSIBLE OLYMPICS",824)
        chip(im,f'SELECTED START    /    {r["key"]}',861,33,540,white,navy,24)
        slash(im,1440,0,550,111,navy,52)
        rate = {5:"0.5×",10:"1×",20:"2×"}[speed]
        text(im,"FINAL" if i>=r["stop"] else rate,1533,57,27,gold,width=110)
        text(im,f"{t/TICK:.2f} s",1868,55,47,white,1.,"BlackItalic",227)
        if i>=r["stop"]:
            note = effect(r["delta"])
        elif t<min(z[2] for z in lanes):
            note = "Both rivals are reading the same stride."
        elif t>=min(len(z[1])-1 for z in lanes):
            note = "A fall ends the run. Final distance stands."
        elif speed==5:
            note = "Slow motion    /    Watch the next footfall"
        else:
            note = "Two seconds after a call, left drive drops to 35%."
        slash(im,298,160,1324,70,navy,26)
        text(im,note,960,195,34,white,.5,"BlackItalic",1216)
        return im


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--preview",action="store_true")
    parser.add_argument("--copy",type=Path)
    parser.add_argument("--gpu",action="store_true")
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    film = WhatIf()
    if args.verify:
        production.verify_film(film,args.folder)
    elif args.copy:
        production.compressed(film,args.folder,args.copy,args.gpu)
    else:
        production.make(film,args.folder,args.gpu,args.preview)
