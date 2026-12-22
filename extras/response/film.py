"""What if the runner took the same warning at a different time? Reconstruct the chosen games."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json

import cv2 as cv
import mujoco as mj
import numpy as np

from response import engine as e, exam, games, uninterrupted as live
from response.pilot import read
from rival import film as stage, production
from rival.film import AA, COLD, FROST, LAP, MINT, PALETTE, RED, chip, ease, gold, marque, navy, slash, text, white


TICK = 500
NAMES = ("Immediate", "Learner")
DELAYS = np.array(e.LAGS)/e.t.HZ
assert e.t.HZ*4 == TICK and e.t.END*4 == LAP
assert e.t.DELAY*4 == 1000 and e.t.DURATION*4 == 3500


def schedule(lanes):
    """Run the warning at natural speed. Slow down around the first fall or return to power."""
    signal = lanes[0][2]
    assert signal == lanes[1][2]
    first = min(len(x)-1 for _,x,_ in lanes)
    focus = first if first<LAP else signal+4500
    stops = sorted({0, max(0,signal-275), signal, min(LAP,signal+1200),
                    max(0,focus-410), min(LAP,focus+175), LAP})
    frames = []
    for a,b in zip(stops,stops[1:]):
        step = 5 if focus-410<=a<focus+175 else 10 if signal-275<=a<signal+1200 else 20
        frames.extend((t,step) for t in range(a,b,step))
    return frames+[(LAP,10)]


def lens(lanes,t):
    """Same world scale for the pair. Stay close until their relative positions diverge."""
    pct = ease((t-min(1450,max(420,lanes[0][2]-735)))/875)
    x = [v[min(t,len(v)-1)] for _,v,_ in lanes]
    close = 110./(1+(abs(x[1]-x[0])*110/1240)**8)**(1/8)
    scale = 48*(1-pct)+close*pct
    origin = 351*(1-pct)+(1050-np.mean(x)*scale)*pct
    assert all(310<k*scale+origin<1865 for k in x)
    return scale,origin


def label(seconds):
    return f"{seconds:.1f} s" if seconds else "No delay"


def path(q,check):
    env,_ = e.t.lane(e.RUNNER)
    env.reset(options=dict(key=check["key"],event="earth"))
    obj = mj.MjData(env.model)
    assert len(q)==check["stop"]*4+1 and np.isfinite(q).all()
    assert sha256(q[4::4].tobytes()).hexdigest()==check["trace"]
    body = stage.poses(q)
    for tick in np.unique(np.r_[np.arange(0,len(q),91),len(q)-1]):
        obj.qpos[:] = q[tick]
        mj.mj_fwdPosition(env.model,obj)
        native = stage.capsules(env.model,obj,env.ids,[0,2],[0.,0.])
        np.testing.assert_allclose(native,body[tick],atol=1.e-10,rtol=0.)
    x = q[:,0]-q[0,0]
    assert abs(x[-1]-check["metres"])<1.e-10
    body[:,:,:,0] -= q[0,0]
    return body,x,4*int(e.t.TIMES[check["slot"]])


def reproduce(cast, reference):
    """Both opponents decide online. Check every delay against the registered score."""
    key = int(cast["key"])
    method,seed = cast["opponent"],int(cast["rival"])
    assert int(cast["seed"])==live.m.SEEDS[0]
    truth = [r for r in reference if int(r["key"])==key and r["kind"]=="responsive"]
    assert [int(r["planned"]) for r in truth]==list(e.LAGS)
    records,lanes = [],[]
    for choose in (lambda x:0, live.first()):
        row,x,q = e.match(key,None,choose,True,e.rival(method,seed))
        ref = truth[e.LAGS.index(max(0,row["lag"]))]
        for name,item in row.items():
            assert str(item) == ref[name], (name,item,ref[name])
        records.append(row)
        lanes.append(path(q,row))
    change = records[1]["metres"]-records[0]["metres"]
    assert abs(change-float(cast["gain"]))<1.e-10
    assert records[0]["before"]==records[1]["before"]
    prefix = min(lanes[0][2]+1,*[len(a[1]) for a in lanes])
    np.testing.assert_array_equal(lanes[0][0][:prefix],lanes[1][0][:prefix])
    j = e.LAGS.index(max(0,records[1]["lag"]))
    return dict(key=key,j=j,records=records,lanes=lanes,gain=change,opponent=method,
                outcomes=np.array([float(r["metres"]) for r in truth]))


def final_stats():
    metrics = read(exam.DEST/"measures.csv")
    selected = (("control","wait-0.0"), ("responsive","training-constant"), ("responsive","soft"))
    def get(test,a,b):
        r, = [x for x in metrics if (x["exam"],x["practice"],x["method"])==(test,a,b)]
        assert int(r["starts"])==480
        return float(r["metres"])
    return [[get(test,a,b) for test in exam.NAMES] for a,b in selected]


class WarningFilm:
    name = "Should_I_Listen"

    def __init__(self):
        exam.audit(exam.DEST,False)
        live.compare(live.DEST)
        cast = read(exam.DEST/"film.csv")
        assert len(cast)==2 and cast[0]["key"]!=cast[1]["key"]
        reference = read(games.PUBLIC/"exam/responses.csv")
        self.stats = final_stats()
        self.fixed = json.loads((exam.DEST/"receipt.json").read_text())["info"]["delays"][0]
        self.bg = stage.fade(stage.course(0,60,0,True))
        self.evidence = dict(selected=cast,first_seed=live.m.SEEDS[0],rows=[],
                             study=exam.sha(exam.DEST/"receipt.json"),live=exam.sha(live.DEST/"receipt.json"),
                             program=exam.sha(Path(__file__)),statistics=self.stats)
        self.races,self.stills,self.beats = [],[95],[(0,"intro")]
        end = 0
        for i,item in enumerate(cast):
            r = reproduce(item,reference)
            self.evidence["rows"].append(r["records"])
            lanes = r["lanes"]
            frames = schedule(lanes)
            for t,_ in frames:
                lens(lanes,t)
            first = end+(151 if i else 325)
            stop = first+len(frames)
            graph = stop+100
            end = graph+255
            r.update(first=first,stop=stop,graph=graph,end=end,frames=frames)
            self.races.append(r)
            self.beats.extend([(first,"go"),(graph,"tick")])
            mark = lanes[0][2]
            def at(tick):
                return first+next(k for k,(t,_) in enumerate(frames) if t>=tick)
            self.beats.extend([(at(mark),"tick"),(at(mark+1000),2)])
            for _,x,_ in lanes:
                if len(x)-1<LAP:
                    self.beats.append((at(len(x)-1),3))
            self.stills.extend([at(mark+155),at(mark+1180),stop+43,graph+167])
        self.beats.append((end,"end"))
        self.beats = sorted(set(self.beats),key=lambda a:a[0])
        self.outro = end
        self.total = self.outro+365
        self.stills.append(end+204)

    def intro(self,n):
        im = self.bg.copy()
        chip(im,"THE IMPOSSIBLE OLYMPICS    /    SELECTED REPLAYS",78,60,905,gold,navy,26)
        text(im,"Would you trust the warning?" if not n else "A different timing. Same choice?",
             89,215,80,white,face="BlackItalic",width=1736)
        text(im,"A rival watches Relay run. Its call cuts left drive to 35% two seconds later.",
             94,337,40,FROST,face="Bold",width=1727)
        for i,clue in enumerate(("Shows the warning to Relay straight away.",
                                 "Reads the stride and chooses how long to wait.")):
            y = 439+161*i
            slash(im,70,y,1782,137,navy,38)
            slash(im,70,y,58,137,PALETTE[i],38)
            text(im,NAMES[i],170,y+68,47,PALETTE[i],face="BlackItalic")
            text(im,clue,578,y+69,38,white,face="Bold",width=1185)
        text(im,"Only the runner’s warning can change. The motor loses power at the same instant.",
             92,841,36,gold,face="Bold",width=1724)
        text(im,"Two selected examples. Both use the same trained legs.",960,984,40,white,.5,"BlackItalic",1750)
        return im

    def alternatives(self,r,f):
        im = self.bg.copy()
        chip(im,f'REPLAY   /   START {r["key"]}   /   ALL SIX CHOICES',78,61,848,gold,navy,25)
        text(im,"Was the wait worth it?",88,203,75,white,face="BlackItalic")
        text(im,"How far Relay ran after each choice, including the run-up",92,311,39,FROST,face="Bold")
        high = max(10.,10*np.ceil(max(r["outcomes"])/10))
        best = int(r["outcomes"].argmax())
        for step,(d,sec) in enumerate(zip(r["outcomes"],DELAYS,strict=True)):
            x = 237+289*step
            y = 739-round(310*d/high*ease((f-step*6)/23))
            colour = PALETTE[1] if step==r["j"] else PALETTE[0] if step==0 else stage.ink("527aa2")
            cv.rectangle(im,(x-78,y),(x+78,739),colour,-1)
            if step==best and f>62:
                cv.rectangle(im,(x-85,y-6),(x+85,745),gold,5,AA)
            if f>step*6+24:
                text(im,f"{d:.2f} m",x,y-41,34,white,.5,"BlackItalic")
            text(im,label(sec),x,784,30,FROST,.5,"Bold")
            if step==r["j"] or step==0:
                text(im,NAMES[int(step==r["j"])],x,844,32,colour,.5,"BlackItalic")
        text(im,"Delay before Relay sees the warning    /    Gold marks the best choice in hindsight",
             960,973,33,white,.5,"Bold",1740)
        return im

    def result(self):
        im = self.bg.copy()
        chip(im,"THE WHOLE TEST   /   480 STARTS   /   12 RIVALS",77,62,850,gold,navy,26)
        text(im,"What happened across all races?",90,213,77,white,face="BlackItalic",width=1733)
        text(im,"Same warning times. We also shuffled them between starts.",96,334,40,FROST,face="Bold")
        for j,name in enumerate(("Rival reacts","Times shuffled")):
            text(im,name,1080+518*j,444,37,gold,.5,"BlackItalic")
        labels = ["Immediate",f"Always wait {self.fixed:.1f} s" if self.fixed else "Training pick  /  immediate",
                  "Learner"]
        for i,d in enumerate(self.stats):
            y = 500+126*i
            slash(im,76,y,1773,106,navy,33)
            text(im,labels[i],142,y+53,39,[PALETTE[0],FROST,PALETTE[1]][i],face="BlackItalic",width=660)
            for j,val in enumerate(d):
                text(im,f"{val:.2f} m",1080+518*j,y+53,46,white,.5,"BlackItalic")
        text(im,"Mean distance over eight trained learners. The two replays showed one of them.",
             960,979,32,white,.5,"Bold",1750)
        return im

    def frame(self,i):
        if i>=self.outro:
            return self.result()
        n = int(i>=self.races[0]["end"])
        r = self.races[n]
        if i<r["first"]:
            return self.intro(n)
        if i>=r["graph"]:
            return self.alternatives(r,i-r["graph"])
        t,speed = r["frames"][min(i,r["stop"]-1)-r["first"]]
        scale,origin = lens(r["lanes"],t)
        im = stage.course(t,scale,origin,n==1)
        stage.projection(im,r["lanes"],t,scale,origin,NAMES)
        marque(im,"SHOULD I LISTEN?   /   RELAY","THE IMPOSSIBLE OLYMPICS",810)
        chip(im,f'SELECTED START   /   {r["key"]}',860,31,540,white,navy,25)
        slash(im,1440,0,550,111,navy,52)
        rate = {5:"0.5×",10:"1×",20:"2×"}[speed]
        text(im,"FINAL" if i>=r["stop"] else rate,1533,57,27,gold,width=110)
        text(im,f"{t/TICK:.2f} s",1868,55,47,white,1.,"BlackItalic",227)
        signal = r["lanes"][0][2]
        lag = round(DELAYS[r["j"]]*TICK)
        if i>=r["stop"]:
            effect = r["gain"]
            note = f'The learner ran {abs(effect):.2f} m '+("farther." if effect>0 else "less.")
        elif t<signal:
            note = "Both copies of Relay are taking identical strides."
        elif signal<=t<signal+1000:
            note = f'The learner chose a {lag/TICK:.1f} s delay.'
            if lag:
                y = stage.FLOOR[1]-56
                if t<signal+lag and t<len(r["lanes"][1][1])-1:
                    cv.rectangle(im,(5,y-22),(251,y+22),navy,-1)
                    text(im,"SIGNAL HELD",24,y,23,gold,0,"Black",215)
        elif min(len(l[1])-1 for l in r["lanes"])<=t:
            note = "A fall ends that run. Its distance stands."
        elif t<signal+4500:
            note = "Both left legs now have 35% drive."
        else:
            note = "Both motors are back at full strength."
        slash(im,295,152,1330,70,navy,28)
        text(im,note,960,187,34,white,.5,"BlackItalic",1210)
        return im


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--preview",action="store_true")
    parser.add_argument("--copy",type=Path)
    parser.add_argument("--gpu",action="store_true")
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    film = WarningFilm()
    if args.verify:
        production.verify_film(film,args.folder)
    elif args.copy:
        production.compressed(film,args.folder,args.copy,args.gpu)
    else:
        production.make(film,args.folder,args.gpu,args.preview)
