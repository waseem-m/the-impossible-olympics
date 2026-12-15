"""Unscored illustration of three reward definitions. Same ice start as the loophole film."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter1d

from actors import actor
from arena import script
from art import H,W,background,runner,text,slash,navy,white,gold,ink
from batch import records,write_json
from broadcast import traces
from credit import CASE,CASE_KEY,folder
from film import cache,capture
from optics import dolly
from protocol import ROOT
from sideshow import encode,verify

NAME="rewards"
ORDER=("effort","distance","upright")
TAGS=("EFFORT COST","DISTANCE","UPRIGHT")
KIT=(ink("ffad4b"),ink("28d5ff"),ink("65feb4"))
SAMPLES=(15,170,218,232,272,307,366,580,742,853,888,930,1001,1016,1021,1040,1176,1244,1519)
PROOF=Path("cache")/(NAME+".json")


def shoot(strict):
    files=[folder(CASE,k)/"1024.pt" for k in ORDER]
    tape=script(2,2)
    paths=[capture(CASE_KEY,actor(p),tape) for p in files]
    if strict:
        saved=records(ROOT/"generated/tables/credit_case.csv")
        assert len(saved)==3
    readings=[]
    for kind,r in zip(ORDER,paths):
        np.testing.assert_array_equal(r["q"][0],paths[0]["q"][0])
        dx=np.diff(r["x"][::5])
        down=np.cos(r["q"][5::5,2])<0
        vals=dict(metres=r["x"][-1],score=np.minimum(dx, np.where(down,0.,np.inf)).sum(),
                  inverted=down.sum()/20)
        if strict:
            ref,=[x for x in saved if x["objective"]==kind]
            assert int(ref["seed"])==CASE and int(ref["start"])==CASE_KEY and ref["track"]=="222"
            for k,v in vals.items():
                assert abs(v-float(ref[k]))<1e-9,(kind,k,v,ref[k])
        readings.append(dict(reward=kind,**vals))
    doc=cache(NAME,paths,tape,CASE_KEY,0,256,files,readings=readings,case_seed=CASE,
              chosen_after_inversion=True,scoring_frequency=20)
    # The distance-only lane must recreate the exact pre-existing failure.
    original=json.loads(Path("cache/loophole.json").read_text())
    assert doc["paths"][1]==original["paths"][1] and doc["seed"]==original["seed"]
    print(readings,flush=True)
    if strict:
        write_json(PROOF,doc)


class Race:
    def __init__(self,replay):
        self.data=dict(np.load("cache/"+NAME+".npz"))
        self.replay=replay
        self.dist=self.data["x"]
        self.chapter=0
        self.actors=range(3)
        self.worlds=np.full(1280,2)
        self.changes=np.array([],int)
        self.cam,self.scale=dolly(self.dist)
        if replay:
            # Same centre and scale for all lanes. Only this excerpt uses a close camera.
            self.cam=gaussian_filter1d(self.dist.mean(axis=0),12,mode="nearest")
            self.scale[:]=110.
        xx=self.dist[:,::5]
        self.down=np.cos(self.data["q"][:,5::5,2])<0.
        dx=np.diff(xx,axis=1)
        self.credit=np.column_stack([np.zeros(3),np.cumsum(np.where(
            self.down,np.minimum(dx,0),dx),axis=1)])
        self.time=self.down.sum(axis=1)/20.
        self.first=(np.flatnonzero(self.down[1])[0]+1)*5

    def frame(self,t,start=0,end=0):
        im=np.empty((H,W,3),np.uint8)
        s,cam=self.scale[t],self.cam[t]
        bases=background(im,2,cam,s,t,3)
        for j,base in enumerate(bases):
            color=KIT[j]
            traces(im,self.data,j,t,base,cam,s,2,color)
            x,p=runner(im,self.data,j,t,base,cam,s,color,2)
            width=290
            if self.replay:
                left=32
                y=base-100
            else:
                left=int(max(15,x-width-.64*s))
                y=base-139
            slash(im,left,y,width,46,navy,15)
            text(im,TAGS[j],left+23,y+22,24,color)
            text(im,f"{self.dist[j,t]:z.2f} m",left+width-18,y+22,23,white,1,"Heavy")
        slash(im,-98,0,1102,111,navy,62)
        for i,c in enumerate(KIT):
            slash(im,33+33*i,20,52,57,c,29)
        text(im,"THE IMPOSSIBLE OLYMPICS",169,35,42)
        text(im,"ATLAS    /    THREE REWARDS",169,76,30,gold)
        text(im,"SELECTED CASE",919,77,20,white,1,"Heavy")
        slash(im,1408,0,558,74,navy,34)
        text(im,"REPLAY   /   HALF SPEED" if self.replay else "ALL ICE    /    25% GRIP",1465,36,23,gold)
        text(im,f"{t/100:05.2f} s",1882,36,34,white,1,"Black")
        if start:
            slash(im,300,163,1320,171,navy,60)
            text(im,"CAN WE STOP THE UPSIDE-DOWN SPRINT?",960,218,46,white,.5)
            text(im,"Same training seed and ice start. Only the reward changes.",960,281,33,gold,.5,"Heavy")
            if start<=75:
                slash(im,890,350,140,91,navy,20)
                text(im,str((start-1)//25+1),960,394,62,gold,.5)
        elif end>300:
            slash(im,450,194,1020,99,navy,35)
            text(im,"REWIND TO THE FIRST FLIP",960,241,46,gold,.5)
        elif end:
            slash(im,210,126,1500,293,navy,70)
            text(im,"ONE ICE START    /    NO CUP POINTS",960,166,35,white,.5)
            for x,label in zip((422,784,1115,1432),("TRAINING RULE","TRAVEL","UPRIGHT CREDIT","INVERTED")):
                text(im,label,x,221,24,gold,.5,"Heavy")
            for j,rule in enumerate(("Effort cost","Distance","Upright credit")):
                y=267+j*52
                text(im,rule,422,y,35,KIT[j],.5,"Black")
                for x,v,unit in zip((784,1115,1432),(self.dist[j,-1],self.credit[j,-1],self.time[j]),("m","m","s")):
                    text(im,f"{v:.2f} {unit}",x,y,33,white,.5,"Heavy")
        elif t<self.first and not self.replay:
            slash(im,476,157,968,122,navy,37)
            text(im,"WATCH THE MIDDLE LANE",960,194,37,KIT[1],.5)
            text(im,"Distance alone pays for every metre.",960,245,30,white,.5,"Heavy")
        else:
            slash(im,266,154,1388,169,navy,53)
            text(im,"MIDDLE LANE    /    DISTANCE",560,204,27,KIT[1],.5)
            text(im,"Cancel forward gains while inverted.",560,265,25,white,.5,"Heavy")
            # Credit changes only on the 20 Hz decision clock.
            for x,label,v in ((1010,"TRAVEL",self.dist[1,t]),(1393,"IF RESCORED",self.credit[1,t//5])):
                text(im,label,x,200,24,gold,.5,"Heavy")
                text(im,f"{v:z.2f} m",x,262,51,white,.5,"Black")
        return im


def timeline():
    heat=Race(False)
    slow=Race(True)
    seq=[(heat,0,k,0) for k in range(225,0,-1)]
    seq+=[(heat,t,0,0) for t in range(0,1280,2)]
    seq+=[(heat,1280,0,k+301) for k in range(50)]
    seq+=[(slow,t,0,0) for t in range(45,380)]
    seq+=[(heat,1280,0,k+1) for k in range(300)]
    assert len(seq)==1550
    for r,t,_,_ in seq:
        left=960+(r.dist[:,t]-r.cam[t])*r.scale[t]
        assert left.min()>r.scale[t]*1.1 and left.max()<W-r.scale[t]*1.1
        if r.replay:
            assert left.min()>333+r.scale[t]*1.1
    return seq


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("preview","film","verify"))
    task=p.parse_args().task
    shoot(task!="preview")
    if task=="preview":
        seq=timeline()
        for i in SAMPLES:
            h,t,b,e=seq[i]
            assert cv.imwrite("stills/rewards-%d.jpg"%i,h.frame(t,b,e))
    else:
        if task=="film":
            encode(NAME,timeline)
        verify(NAME,timeline,SAMPLES)

