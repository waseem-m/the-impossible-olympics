"""The relay of one. Show the chosen run, the failed control and the full layout test."""
import cv2 as cv
import numpy as np

from teacher import order_check as check
from teacher.relay import CLINIC
from clinic import stage as a
from clinic.stage import (AA,COLD,ICE,RED,SHADOW,navy,colors,white,gold,
                          text,chip,slash,badge)

assert a.Path(a.__file__).resolve().parent.parent==CLINIC
EARLY,LATE,RUN = colors[1],colors[0],colors[2]
ROLES = ("first","last","middle","both","end")
NEON = (EARLY,LATE,RUN,LATE,EARLY)
WORDS = ("Old self","Graduate","Relay","Stay","Wait")
AGE = {104:("OLD",EARLY),128:("GRAD",LATE)}
S = check.EXAMPLE


def prepare():
    check.verify()
    runners,proof = {},{}
    for tag,title,col in zip(ROLES,WORDS,NEON,strict=True):
        row,lane = check.fixed(S,S%6,tag)
        written = next(v for v in check.n.rows(check.PUBLIC/"example.csv") if v["script"]==tag)
        for k,v in row.items():
            assert ("" if v is None else str(v))==written[k],(tag,k,v,written[k])
        runners[tag] = a.Run(title,row,lane.poses.copy(),col)
        proof[tag] = row
    assert [runners[k].ok for k in ROLES]==[False,False,True,False,True]
    assert runners["last"].hit>0 and runners["first"].hit>0 and runners["both"].hit<0
    times = [4*proof["middle"][f"signal{i}"] for i in (2,3)]
    assert times==[2020,3228]
    for k,tick in zip(("first","both"),times,strict=True):
        np.testing.assert_array_equal(runners[k].q[:tick+1],runners["middle"].q[:tick+1])
        assert not np.array_equal(runners[k].q[tick+1],runners["middle"].q[tick+1])
    report = check.n.rows(check.PUBLIC/"summary.csv")
    return runners,proof,times,report


def head(im,t,scene,rate):
    a.title(im,scene,f"SELECTED EXAMPLE     /     START {S}")
    slash(im,1528,1,460,108,navy,35)
    text(im,rate,1595,54,25,gold,.5,"BlackItalic",107)
    text(im,f"{t*.002:.3f} s",1870,54,43,white,1.,"BlackItalic",201)


def recipe(im,y,title,color,ages,show):
    text(im,title,158,y,46,color,0.,"BlackItalic",430)
    for j,code in enumerate(ages):
        col = AGE[code][1]
        x = 646+j*356
        if j:
            cv.line(im,(x-87,y),(x+6,y),ICE,5,AA)
        slash(im,x,y-43,282,86,col if show>=j else SHADOW,22)
        if show>=j:
            text(im,AGE[code][0],x+141,y+1,38,navy,.5,"BlackItalic",215)


def lineup(roles,t,subtitle,title,note,night):
    im = a.dark(night)
    a.title(im,"THE RELAY OF ONE",subtitle)
    text(im,title,140,236,72,white,0.,"BlackItalic",1650)
    text(im,"CONTROLLER",158,364,25,COLD)
    for j,h in enumerate((32,22,12)):
        text(im,f"BAR {j+1}   /   {h} cm",787+j*356,364,25,COLD,.5)
    for i,k in enumerate(roles):
        ix = ROLES.index(k)
        recipe(im,488+148*i,WORDS[ix],NEON[ix],check.SCRIPTS[k],(t-5*i)//7)
    a.c.audience(im,note)
    return im


def guide(im,on,stage):
    # Bar changes are triggered by the two rising edges on the relay's own observation.
    for j,n in enumerate((104,128,104)):
        x = 478+j*332
        tag,color = AGE[n]
        if stage==j:
            slash(im,x-6,153,302,76,white,16)
        slash(im,x,158,290,66,color if stage==j else navy,16)
        text(im,f"{j+1}    {tag}",x+145,192,34,navy if stage==j else color,.5,"BlackItalic")
    if on:
        badge(im,42,165,342,"POLICY SWITCH",gold)
        chip(im,"BOTTOM LANE",1518,170,320,gold,navy,24)


def findings(report,t):
    im = a.dark(True)
    a.title(im,"THE RELAY OF ONE","24 NEW POSES    /    SIX ORDERS PER POSE")
    text(im,"How often did it work again?",112,217,69,white,0.,"BlackItalic",1680)
    text(im,"144 races per strategy",114,316,34,COLD)
    for j,tag in enumerate(("ONE CLEAR","TWO CLEAR","ALL THREE","FINISH")):
        text(im,tag,874+259*j,316,25,COLD,.5,"BlackItalic",219)
    data = {v["script"]:v for v in report if v["order"]=="all"}
    for i,k in enumerate(ROLES):
        v = data[k]
        assert int(v["n"])==144
        assert int(v["legal"])==0
        y = 417+89*i
        col = NEON[i]
        text(im,WORDS[i],115,y,37,col,0.,"BlackItalic",245)
        for j,age in enumerate(check.SCRIPTS[k]):
            x = 411+j*100
            slash(im,x,y-18,91,36,AGE[age][1],12)
            text(im,AGE[age][0],x+46,y,20,navy,.5,"BlackItalic",70)
        for j,field in enumerate(("one","two","three","legal")):
            count = int(v[field])
            x = 874+259*j
            accent = RED if j==3 else white
            slash(im,x-101,y-31,202,62,SHADOW,11)
            if t>=j*8+i*2:
                if count:
                    slash(im,x-101,y-31,max(8,round(202*count/144)),62,col,3)
                text(im,str(count),x,y+2,34,accent,.5,"BlackItalic",119)
    text(im,"Search found five finishes on two starts. Six winning starts were required to train a student.",
         960,895,31,white,.5,"Black",1715)
    a.c.audience(im,"Even in the original height order, all 24 new starts defeated the relay.")
    return im


class Film:
    name = "Relay_of_One"

    def __init__(self):
        self.r,self.rows,self.cues,self.report = prepare()
        self.first = a.Track([self.r[k] for k in ROLES[:3]])
        self.other = ("both","end","middle")
        self.second = a.Track([self.r[k] for k in self.other],True)
        self.evidence = dict(start=S,selection="fastest new Academy finish",seed=3302,
                             example=self.rows,changes=self.cues,replication=self.report,
                             ruling=a.sha(check.RULE),source=a.sha(check.PUBLIC/"receipt.json"))
        self.intro = 190
        self.go = self.intro+242
        self.main = []
        for left,right in zip((0,*self.cues),(*self.cues,self.first.last),strict=True):
            if left:
                self.main.extend([(left,"HOLD")]*75)
            self.main.extend((t,"1x") for t in range(left,right,10))
        self.main.extend([(self.first.last,"HOLD")]*112)
        self.switch = [self.go+self.main.index((k,"HOLD")) for k in self.cues]
        self.half = self.go+len(self.main)
        self.second_go = self.half+237
        self.last = self.cues[1]
        self.replay = [(k,"0.3x") for k in range(self.last-135,self.last+1005,3)]
        self.replay.extend((k,"1x") for k in range(self.last+1005,self.second.last,10))
        self.replay.extend([(self.second.last,"HOLD")]*95)
        self.table = self.second_go+len(self.replay)
        self.total = self.table+355
        self.beats = [(0,"intro"),(self.intro,"intro"),(self.go-25,"tick"),(self.go,"go"),
                      (self.go+round(self.r["last"].hit/10),3),*((v,"tick") for v in self.switch),
                      (self.go+next(i for i,(k,_) in enumerate(self.main) if k>=self.r["middle"].stop),"end"),
                      (self.half,"intro"),(self.second_go+45,"tick"),(self.table,"end")]
        self.stills = [116,self.intro+103,self.go+139,self.switch[0]+15,self.switch[1]+11,
                       self.half-43,self.half+120,self.second_go+236,self.table-59,self.table+229]

    def labels(self,roles,k):
        answers = []
        for name in roles:
            row = self.rows[name]
            cues = [row["signal2"],row["signal3"]]
            stage = sum(j>=0 and k>=j*4 for j in cues)
            age = check.SCRIPTS[name][stage]
            word,col = AGE[age]
            if k>=self.r[name].stop and int(row["fall"])>=0 and int(row["hit"])>=0:
                answers.append(("FELL",RED))
            else:
                answers.append((f"{word}   /   UNIT {age}",col))
        return answers

    def frame(self,i):
        if i<self.intro:
            im = a.dark(False)
            a.title(im,"THE RELAY OF ONE","ACADEMY    /    STUDENT 3302")
            badge(im,143,197,623,"NINE CHECKPOINTS     /     24 STARTS",gold)
            text(im,"216 attempts",135,414,113,white,0.,"BlackItalic")
            text(im,"0 legal finishes",130,610,151,RED,0.,"BlackItalic")
            text(im,"What if the student could swap places with its past self?",144,820,49,ICE,
                 0.,"Black",1616)
            a.c.audience(im,"Three hurdles. One body. The controller can change at each cue.")
            return im
        if i<self.go:
            return lineup(ROLES[:3],i-self.intro,"CHOSEN FROM 768 GUIDED TRIALS",
                          "Who should take the middle jump?",
                          "Old is checkpoint 104. Grad is checkpoint 128. Relay uses both.",False)
        if i<self.half:
            t,speed = self.main[i-self.go]
            stage = sum(t>=v for v in self.cues)
            switch = speed=="HOLD" and t in self.cues
            im = self.first.paint(t,self.labels(ROLES[:3],t))
            head(im,t,"THE RELAY OF ONE",speed)
            guide(im,switch,stage)
            if switch:
                line = ["Second hurdle in view. Let the graduate take over.",
                        "Third hurdle in view. Give control back to checkpoint 104."][stage-1]
            elif t==self.first.last:
                line = self.first.ruling()
            elif t>=self.r["middle"].stop:
                line = "The relay is home. The old checkpoint touched the last bar."
            elif stage==0:
                line = "Watch the bottom lane. It starts with exactly the same motion as the top lane."
            elif stage==1:
                line = "The graduate inherits the speed and balance from the opening jump."
            else:
                line = "The earlier policy is back at the controls in the bottom lane."
            a.c.audience(im,line)
            return im
        if i<self.second_go:
            return lineup(self.other,i-self.half,"REPLAY    /    THE FINAL DECISION",
                          "Does the handoff back matter?",
                          "Stay with the graduate, wait until the last cue, or use the original relay?",True)
        if i<self.table:
            t,speed = self.replay[i-self.second_go]
            im = self.second.paint(t,self.labels(self.other,t))
            head(im,t,"THE FINAL DECISION",speed)
            chip(im,"Same motion in lanes one and three" if t<self.last else
                 "The top lane keeps Grad. Relay goes back to Old.",
                 352,155,1216,white if t<self.last else gold,navy,32)
            line = "Two different relays finish. Leaving the graduate in charge after bar one ends in a fall."
            if t<self.r["both"].stop:
                line = "The leaders share the same approach. Watch the top lane land."
            elif t<self.r["end"].stop:
                line = "Stay falls. Can Wait clear the last hurdle with just one switch?"
            a.c.audience(im,line)
            return im
        return findings(self.report,i-self.table)


if __name__=="__main__":
    a.deliver(Film,__doc__)
