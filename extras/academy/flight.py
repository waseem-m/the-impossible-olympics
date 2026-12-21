"""Physical pilot montage. Same student, same start, three ages."""
import hashlib
import sys
import cv2 as cv
import numpy as np
from academy.environment import OUT
from academy.exam import trial, geometry
from academy.train import sha, SLOT
from academy.checks import read
from lens_extra import (turf,marque,chip,athlete,navy,gold,colors,slash,white,RED,COLD,MINT,
                        snapshot,AA,typefit as txt)
from movies_extra import encode
from art27 import ink

SEED,KEY = 3102,320103
AGES = (16,32,48)
BASE = 831
SCALE = 206
LANES = (318,980,1595)
BEGIN = 145
LAND = BEGIN+10+400+200
END = LAND+135
TOTAL = END+325


def phase(i):
    j = max(0,i-BEGIN)
    if j<10:
        return j*10,"1x"
    if j<410:
        return 100+(j-10),"1/10x"
    return min(1500,500+(j-410)*5),"1/2x"


class JumpExam:
    def __init__(self, root=OUT):
        self.cases = []
        self.proof = []
        rows = read(root/"popquiz.csv")
        for slot in AGES:
            f = root/"solo"/f"up-{SEED}"/f"{slot}.pt"
            r,_,e = trial(f,"up",KEY)
            q = e.trace[:r["stop"]+1].copy()
            pose = np.stack([snapshot(e.model,e.view,e.ids,z,e.x0) for z in q])
            gap = geometry(q)[1]
            matches = [x for x in rows if int(x["seed"])==SEED and int(x["slot"])==slot and int(x["key"])==KEY]
            assert len(matches)==1 and all(str(v)==matches[0][k] for k,v in r.items() if v is not None)
            self.cases.append((r,q,pose,gap))
            self.proof.append(dict(seed=SEED,slot=slot,sha=sha(f),result=r,
                                   qpos=hashlib.sha256(q.tobytes()).hexdigest()))
        assert [r["status"] for r,*_ in self.cases]==["miss","fall","pass"]
        assert all(np.array_equal(self.cases[0][1][0],case[1][0]) for case in self.cases)
        self.rates = {}
        for seed in (3101,3102):
            counts = []
            for slot in range(0,49,8):
                cases = [x for x in rows if int(x["seed"])==seed and int(x["slot"])==slot]
                assert sorted(int(x["key"]) for x in cases)==list(range(320100,320124))
                counts.append(sum(int(x["success"]) for x in cases))
            self.rates[seed] = counts
        assert self.rates[SEED][4]==5
        assert sum(int(r["jumps"]) for r in rows if int(r["seed"])==SEED and int(r["slot"])==32)==24
        self.back = turf(0,LANES[0],SCALE,BASE)
        self.back[923:] = navy
        self.back[:124] = navy

    def curve(self,i):
        im = self.back.copy()
        im[:923] = cv.convertScaleAbs(im[:923],alpha=.18)
        marque(im,"THE LANDING EXAM","THE OLYMPIC ACADEMY",910)
        chip(im,"24 STARTS PER CHECKPOINT",1355,30,500,gold,navy,25)
        txt(im,"Same lesson. Different learning curves.",104,213,58,white,face="BlackItalic")
        txt(im,"Passes out of 24 on the same vertical jump test",107,282,33,COLD)
        left = 169
        for k in (0,6,12,18,24):
            y=783-17*k
            cv.line(im,(left,y),(1549,y),ink("547098"),2,AA)
            txt(im,str(k),left-25,y,29,white,1.)
        for k in range(7):
            txt(im,f"{k*8*SLOT/1e6:.2f} M",left+230*k,837,28,COLD,.5)
        txt(im,"PPO decisions",858,893,26,COLD,.5)
        for j,(seed,counts) in enumerate(self.rates.items()):
            c = (colors[1],gold)[j]
            nodes = [(left+230*k,783-17*v) for k,v in enumerate(counts)]
            for k,((x,y),(u,v)) in enumerate(zip(nodes,nodes[1:])):
                progress = np.clip((i-35-k*18)/18,0.,1.)
                if progress>0.:
                    cv.line(im,(x,y),(int(x+(u-x)*progress),int(y+(v-y)*progress)),c,7,AA)
            for k,(x,y) in enumerate(nodes):
                if i>=34+k*18:
                    cv.circle(im,(x,y),11,navy,-1,AA)
                    cv.circle(im,(x,y),8,c,-1,AA)
                    if k:
                        txt(im,str(counts[k]),x,y+(-31 if (j==0) != (k==6) else 31),27,c,.5)
            txt(im,("Other seed","On screen")[j],1603,520+85*j,31,c)
        txt(im,"At 1.05 million decisions the filmed policy jumped on all 24 starts. Only five attempts passed.",960,1002,37,
            white,.5,width=1790)
        return im

    def frame(self,i):
        if i>=END:
            return self.curve(i-END)
        tick,speed = phase(i)
        im = self.back.copy()
        marque(im,"FLIGHT SCHOOL","THE OLYMPIC ACADEMY",760)
        chip(im,"VERTICAL JUMP   /   PILOT",821,28,440,white,navy,24)
        chip(im,"PAUSED" if i<BEGIN or tick==1500 else speed+" SPEED",1290,28,290)
        slash(im,1610,-6,365,104,navy,36)
        txt(im,f"{tick/500:.3f} s",1758,48,49,white,.5,"BlackItalic")
        if i<BEGIN:
            line = "Which version sticks the landing?"
        elif tick<500:
            line = "Watch the white rulers. Who goes highest?"
        elif tick<1500:
            line = "Now watch the landing. Who stays steady until 3 seconds?"
        else:
            line = "One athlete. Three checkpoints. One clean pass."
        chip(im,line,323,168,1274,gold,navy,30)
        for j,(slot,c,x0,(r,q,pose,gap)) in enumerate(zip(AGES,colors,LANES,self.cases)):
            k = min(tick,r["stop"])
            cx = x0+SCALE*q[k,0]
            chip(im,f"{slot*SLOT/1e6:.2f} M   DECISIONS",x0-195,274,390,c,navy,25)
            cv.line(im,(x0,BASE-13),(x0,BASE+18),white,7,AA)
            for sign in (-1,1):
                xx = round(x0+sign*.6*SCALE)
                cv.line(im,(xx,BASE+8),(xx,BASE+20),gold,5,AA)
            athlete(im,"walk",pose[k]*[SCALE,-SCALE]+[x0,BASE],c,SCALE,BASE,cx,k/500.)
            if k>70 and gap[k]>.03:
                x = int(cx+127)
                y = int(BASE-gap[k]*SCALE)
                cv.line(im,(x,BASE),(x,y),white,3,AA)
                for h in (BASE,y):
                    cv.line(im,(x-9,h),(x+9,h),white,3,AA)
                chip(im,f"{gap[k]*100:.0f} cm",x+13,y-20,130,white,navy,23)
            if tick>=r["stop"]:
                flag = ("No jump","Fell","Passed")[j]
                chip(im,flag,x0-145,864,290,MINT if r["success"] else RED,navy,28)
            else:
                chip(im,("First steps","Midterm","Final test")[j],x0-145,864,290,white,navy,25)
        txt(im,"ONE START   /   320103",50,1001,27,gold)
        note = ("All three use the same body and starting pose." if i<BEGIN else
                "The white rulers measure the lowest point of the entire body." if tick<500 else
                "A fall freezes that lane. The test continues for the others." if tick<1500 else
                "Time for the other 23 starts. Was this typical?")
        txt(im,note,535,1001,34,white,width=1310)
        return im


if __name__=="__main__":
    film = JumpExam()
    frames = [0,BEGIN+180,BEGIN+345,BEGIN+471,LAND+10,END+210]
    dest = OUT/"films"
    dest.mkdir(exist_ok=True)
    if "--preview" in sys.argv:
        grid = np.stack([cv.resize(film.frame(i),(512,288),interpolation=cv.INTER_AREA) for i in frames])
        cv.imwrite(str(dest/"flight.jpg"),np.vstack([np.hstack(grid[k:k+2]) for k in (0,2,4)]))
    else:
        encode("Flight_School",TOTAL,film.frame,[(0,"intro"),(BEGIN,"go"),(LAND,"end"),(END,"intro")],
               destination=dest,stills=frames,evidence=dict(tapes=film.proof,rates=film.rates))
