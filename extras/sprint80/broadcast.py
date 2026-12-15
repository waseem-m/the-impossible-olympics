"""Standard filmed start and a tick-by-tick replay of the same race."""
import sys
import cv2 as cv
import numpy as np
import mujoco as mj
from sprint80.race import race,ROOT,sha
from sprint80.margin import clearance
from track import backdrop,race_camera,BASES,TOP
from extra_screen import concept_free
from lens_extra import (snapshot,colors,chip,slash,typefit as txt,athlete,marque,
                        navy,white,gold,draw_bar,MINT,COLD,AA)
from movies_extra import encode

ROSTER=[("safe","SAFE","Finish bonus"),("fast","FAST","Time bonus"),("win","WIN","Beat a rival")]
GO=250


class Heat:
    def __init__(self):
        self.lanes=[]
        self.evidence=[]
        self.cam=self.scale=None
        for arm,name,desc in ROSTER:
            file=f"confirm/{arm}-true-701/64.pt"
            result,e=race(file,81001,"wide")
            assert result["time"] and clearance(e)[0]=="separated"
            self.lanes.append((result["time"],e,mj.MjData(e.model)))
            self.evidence.append(dict(arm=arm,file=file,sha=sha(ROOT/file),key=81001,
                                      bars=e.bars,ticks=e.stop,jumps=result["jumps"]))
        self.times=sorted(r[0] for r in self.lanes)
        self.photo=GO+(self.times[-1]+1)//2+35
        self.end=self.photo+4*(56+self.times[-1]-self.times[0])
        self.total=self.end+210

    def frame(self,i):
        zoom=i>=self.photo
        final=i>=self.end
        tick=max(0,2*(i-GO))
        if zoom:
            elapsed=i-self.photo
            tick=self.times[0]-55+elapsed//4
            if final:
                tick=self.times[-1]
        tick=min(tick,self.times[-1])
        t=tick/100
        xs=[e.trace[min(tick,stop),0]-e.x0 for stop,e,_ in self.lanes]
        if zoom:
            s=114.
            cam=80+(1100-1380)/s
        else:
            cam,s=race_camera(min(xs),max(xs),48.,.02,self.cam,self.scale)
            self.cam,self.scale=cam,s
        origin=1100-cam*s
        im=np.empty((1080,1920,3),np.uint8)
        backdrop(im,0,cam,s,t,False)
        concept_free(im,0,cam)
        line=round(origin+80*s)
        if line<1920:
            for y in range(TOP,941,12):
                cv.rectangle(im,(line-6,y),(line+6,y+11),white if (y-TOP)%24 else navy,-1)
            cv.line(im,(line,TOP),(line,941),gold,2)
            chip(im,"80 m",line-55,TOP-50,110)
        for lane,((stop,e,d),x,y,(_,name,desc),color) in enumerate(zip(
                self.lanes,xs,BASES,ROSTER,colors)):
            j=min(tick,stop)
            for b in e.detail:
                xx=origin+b["x"]*s
                if 305<xx<1920:
                    done=b["check"]<=j
                    draw_bar(im,xx,y,b["height"],s,"clear" if done else None)
                    if 375<xx<1850:
                        chip(im,"CLEAN" if done else f'{round(b["height"]*100)} cm',
                             round(xx)-55,y-155,110,MINT if done else gold,navy,20)
            pose=snapshot(e.model,d,e.ids,e.trace[j],e.x0)*[s,-s]+[origin,y]
            cx=origin+x*s
            athlete(im,"cat",pose,color,s,y,cx,j/100)
            if zoom:
                z=round(y-e.samples[1][j]*s)
                cv.line(im,(round(cx),z),(round(cx),y),color,2,AA)
                cv.circle(im,(round(cx),z),11,navy,-1,AA)
                cv.circle(im,(round(cx),z),6,white,-1,AA)
            slash(im,-60,y-139,362,122,color,32)
            slash(im,-60,y-139,354,119,navy,32)
            txt(im,name,28,y-109,39,color,face="BlackItalic")
            txt(im,desc,28,y-70,22,white)
            value=(f"#{self.times.index(stop)+1}    {stop/100:.2f} s" if j==stop else
                   f'{x:05.2f} m     {sum(b["check"]<=j for b in e.detail)} / 7')
            txt(im,value,28,y-40,22,MINT if j==stop else COLD)
        title="80 m   /   SEVEN SOLID HURDLES"
        if zoom:
            title="RESULTS   /   ALL SEVEN VERIFIED" if final else "FINISH REPLAY    /    1/8 SPEED"
        marque(im,title,length=970)
        chip(im,"DEVELOPMENT    /    81001",1235,20,373,white,navy,22)
        slash(im,1623,8,338,87,navy,32)
        txt(im,f"{t:05.2f} s",1774,51,46,white,.5,"BlackItalic")
        if i<GO:
            label="Which reward wins?" if i<100 else str((GO-i+49)//50)
            chip(im,label,645,239,630,navy,gold,31)
        if final:
            label=f'{(self.times[1]-self.times[0])/100:.2f} s gap'
            note="One race on one start. Compare win rates across all courses before choosing a reward."
        elif zoom:
            label="Photo finish"
            note="Watch the white torso dots cross the gold line. A finished lane freezes on its first crossing."
        else:
            label="Same start"
            note="Three PPO rewards. The fastest legal finish wins. Touch a hurdle and the race is over."
        chip(im,label,44,1007,342,navy,gold,26)
        txt(im,note,427,1029,29,white,width=1440)
        return im


if __name__=="__main__":
    heat=Heat()
    ids=[55,178,422,630,heat.photo+218,heat.end+122]
    if "--preview" in sys.argv:
        images=[cv.resize(heat.frame(i),(740,416),interpolation=cv.INTER_AREA) for i in ids]
        cv.imwrite(str(ROOT/"preview.jpg"),np.vstack([np.hstack(images[i:i+2]) for i in (0,2,4)]))
    else:
        encode("Cat_80m",heat.total,heat.frame,[(0,"intro"),(100,"tick"),(150,"tick"),
               (200,"tick"),(GO,"go"),(heat.photo,"intro"),(heat.end,"end")],
               destination=ROOT,stills=ids,evidence=heat.evidence)
