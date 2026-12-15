"""Research supplement. Read the checked records, never choose new policies."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean,stdev
from math import sqrt
import hashlib
import json
from report_base import (ROOT,Page,MAIN,BOLD,HEAVY,SLANT,W,H,CW,M,INK,NAVY,DARK,
                         GREY,PALE,PAPER,MUTE,PLUM,BLUE,VIOLET,CYAN,ORANGE,RUST,GOLD,TEAL,QUIET)

R=ROOT/"results"
A=R/"analysis"
FILM=Path("films/stills")
DEST=ROOT/"output"/"pdf"/"Specialist_Events.pdf"


def read(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def load(file):
    return json.loads(file.read_text())


def find(records,**keys):
    rr=[r for r in records if all(r[k]==str(v) for k,v in keys.items())]
    if len(rr)!=1:
        raise ValueError((len(rr),keys))
    return rr[0]


def val(r,field,decimals=2):
    return f"{float(r[field]):.{decimals}f}"


def pct(a):
    return f"{float(a)*100:.0f}%"


def signed(x,places=1):
    y=float(x)
    return f"{y:+.{places}f}" if abs(y)>=.5*(10**-places) else f"{0:.{places}f}"


def intro(p):
    y=p.begin("Problem formulation","What should a specialist learn?",
        "A runner trained on flat ground can gain distance by hitting an obstacle. "
        "A swimmer can move its reference point by bending. First choose what the sport rewards. "
        "Then test what the controller learned.")
    y=p.table(y,["Body","Measurements and controls","What counts in the race"],[
        ["Mechanical cat","21 base readings, 6 motors at 20 Hz","Verified jumps, then clean passes"],
        ["Biped","18 base readings, 6 motors at 125 Hz","Jumps at hurdles or metres on track"],
        ["Swimmer","9 base readings, 2 motors at 25 Hz","Whole-body displacement"]
    ],[94,211,210],pt=10.2,step=25,left=(0,1,2))
    y=p.note(y+7,"Some training arms add features or share commands between motors. Each official comparison here uses 20 s. A biped stops at its first fall. Unreached hurdles remain in the denominator.")
    y=p.heading(y+16,"What the athlete can know")
    y=p.para(y,"A simulation state includes the pose, velocities, clock, physical world, upcoming hurdles and score history. "
        "The policy sees only selected observations. Runners receive body measurements and time left. "
        "Track position and start ID are hidden. A sensor exposes height within 3.6 m. "
        "Some track specialists get a public two-second warning. Hidden future barriers and past bonuses make the observation incomplete.")
    y=p.heading(y+16,"Why Gaussian PPO?")
    y=p.para(y,"Six joints each have a continuous motor range. A diagonal Gaussian policy gives every joint a mean and a learned noise scale. "
        "Sampling explores combinations of torques. A separate value network estimates the return from a measurement. "
        "Proximal Policy Optimization (PPO) lets us reuse each fresh batch for several updates while limiting the incentive for large changes.")
    y=p.callout(y+14,"One update in course notation",
        "Temporal-difference error δ = r + γ V(next) − V(now), with zero next value at a terminal state. "
        "Generalized advantage estimation adds these errors using weights (γλ)<super>j</super>. "
        "If ρ is the new density divided by the old density for the sampled action, PPO maximizes the smaller of "
        "ρA and clip(ρ, 1 − ε, 1 + ε)A. A is the estimated advantage.")
    y=p.heading(y+15,"What actually runs")
    y=p.para(y,"Stable-Baselines3 updates two tanh networks using CPU batches. Motors receive commands clipped to the interval [−1, 1]. "
        "The density ratio uses the original sample. Playback uses the clipped mean without exploration. Several controlled continuations fix old weights or start from saved physical states. "
        "All policy-gradient samples come from the policy being trained. No jump command, demonstration target or extra impulse is supplied.")
    p.note(y+11,"For algorithm comparisons see the parent project. METHODS.md covers the three course sites.")
    p.end()


def judge(p):
    y=p.begin("Hurdle mechanics","A collision has consequences",
        "Each obstacle is a solid MuJoCo box, 11 cm deep along the track. Its location and height are identical for every entrant in a race. Independent lanes prevent one runner from pushing another.")
    y=p.image(y,FILM/"collision-test-0167.jpg",w=282)
    x=M+298
    p.text(x,y-143,"Replay the same motors",13.4,HEAVY,NAVY,w=CW-298)
    p.para(y-133,"On start 81001 the two copies of Jolt match until impact. One hits a 38 cm box. The other has collisions disabled for that box. The controls are identical in both. After 100 ms the solid-bar copy is 24.5 cm behind.",x,CW-298,10.9,14.1,limit=y+5)
    y=p.note(y+8,"The biped tipped forward on impact. Its torso was 11.1 cm farther forward after the same interval. Horizontal progress alone can reward a crash.")
    y=p.heading(y+17,"Four checks for one verified jump")
    y=p.table(y,["Test","Evidence required"],[
        ["Full clearance","Every capsule and its end caps pass the far face of the box."],
        ["No impact","No solver contact or reconstructed overlap with that barrier."],
        ["Flight","At least 80 ms airborne spanning the first torso crossing."],
        ["Landing","Foot contact within 0.25 s of flight ending, then 0.20 s upright."],
    ],[114,401],pt=10.7,step=25,left=(0,1))
    y=p.para(y+11,"The lowest point on the entire body must stay at least 1.5 cm off the floor throughout the flight. A foot must have touched the ground earlier. "
        "The scorer checks poses every 10 ms for the cat and 2 ms for the biped. "
        "The biped falls at a torso height outside (0.8, 2.0) m or an absolute pitch of at least 1 radian. The cat must stay within 1.35 radians during the jump and landing check.")
    y=p.heading(y+15,"Use the right measurement")
    y=p.para(y,"<b>Peak floor gap</b> describes how high the lowest part of the body gets. "
        "<b>Gap to the barrier</b> is the smallest separation from any capsule to the physical obstacle over the recorded poses. "
        "An athlete can jump high yet clip the bar with a trailing foot. A clean pass without flight is recorded separately.")
    p.note(y+13,"Sources include running.py, measure.py, geometry.py and the collision-test film record. The independent capsule-to-box check is performed on selected film sequences. Sampled motion cannot establish a continuous-time minimum between integration instants.")
    p.end()


def landings(p):
    y=p.begin("Biped diagnostics","Landing is part of the jump",
        "A biped can clear a bar and fall backwards on its next step. To find where speed was lost, we followed the centre of mass from the approach to one second after touchdown.")
    film=load(ROOT/"films/four-landings.json")
    y=p.image(y,FILM/"four-landings-0804.jpg",w=299)
    left=M+314
    p.text(left,y-153,"The closest call",14,HEAVY,NAVY)
    p.para(y-142,"One selected biped cleared 32, 34, 39 and 38 cm bars on start 91008. At the third jump, the closest recorded gap was only <b>3.9 mm</b>. It stayed upright for 20 seconds and travelled 44.12 m. Time ran out before the fifth bar.",left,CW-314,10.8,14.1,limit=y+3)
    y=p.note(y+7,"This was touch/full/256. It finished 3 of 16 high development races. The four peak floor gaps on this run were between 43 and 45 cm. Four clean jumps need not indicate precise adaptation.")
    y=p.heading(y+16,"Where the next stride was lost")
    raw=read(R/"selection/landing1/attempts.csv")
    b=[]
    for label,key in (("Next approach","continued"),("Fell first","stopped")):
        group=[r for r in raw if r["outcome"]==key]
        assert all(int(r["jump"]) for r in group)
        b.append([label,len(group),*[f"{mean(float(r[k]) for r in group):.2f}" for k in
                   ("off_moment","off_dx","land_dx","after_dx")]])
    y=p.table(y,["After a jump","Jumps","Momentum","Take-off","Landing","+0.20 s"],b,
              [132,61,94,80,80,68],pt=10.7,step=24,emph=(0,))
    y=p.note(y+7,"Angular momentum about the centre of mass at take-off in kg m²/s. The final three columns give forward centre-of-mass speed in m/s. These are repeated encounters from four controllers on 16 development starts, with no claim of independent samples.")
    y=p.para(y+13,"Both groups had substantial forward speed on landing. The group that fell before the next approach had nearly stopped just 0.20 s later. It also had more backward rotation at take-off. These observations motivated experiments with balance and whole-body feedback. They do not establish that rotation alone caused the falls.")
    y=p.callout(y+17,"Practise the part that goes wrong",
        "Of 384 training starts, 282 produced a clean first passage. We saved every such state, including those followed by falls. Restoring the integration state reproduced the subsequent decisions of the uninterrupted simulation. Some practice episodes began there. Every scored race still began at the blocks.")
    p.note(y+12,"Trace data and definitions are in results/selection/landing1 and tools/landing_report.py. The biped is Walker2d, a planar robot that can hop with both legs together. It does not model a full human athlete.")
    p.end()


def preview(out):
    p=Page(out)
    for page in (intro,judge,landings,slider):
        page(p)
    p.finish()



def slider(p):
    y=p.begin("The height test","What did the runner see?",
        "Run one policy twice from the same reset. The physical bar in both lanes is 40 cm tall. "
        "Give one copy the correct reading and tell the other it is only 12 cm. Look at the feet 6.02 seconds into the race.")
    y=p.image(y,"figures/same-bar-contact.png",w=CW)
    y=p.note(y+4,"Standard start 81001, biped budget/slope/128. Feet in colour. The orange copy lifted clear of 40 cm earlier in the jump, but its left foot caught the bar on the way down. The blue copy made a verified jump. These are physical capsule shapes, drawn from millimetre-rounded positions.")
    y=p.heading(y+14,"Now change the real height too")
    records=[]
    for name,tag in [("cat-91010","Cat  /  selected"),("walk-slope-81001","Biped  /  standard")]:
        raw=read(R/"examples"/name/"audit.csv")
        assert len(set(r["pre"] for r in raw))==1
        for h in (12,26,40):
            r=find(raw,height_cm=h,branch="true")
            u=find(raw,height_cm=h,branch="low")
            assert r["jump"]=="1"
            flag="Jump" if u["jump"]=="1" else "Hit" if u["hit"]=="1" else "Other"
            records.append([tag if h==12 else "",f"{h} cm",f"{float(r['peak_gap'])*100:.1f} cm",
                      f"{float(r['flight']):.3f} s",f"{float(r['closest_m'])*1000:.1f} mm",flag])
    y=p.table(y,["One policy per body","Bar","Peak gap","Flight","Nearest","Told 12"],records,
              [135,57,83,76,91,74],pt=10.5,step=20.8,emph=(2,5))
    y=p.note(y+6,"Peak floor gap, flight and closest distance to the box use the correct reading. The last column repeats that physical course with a fixed 12 cm reading. The cat example is selected from validation start 91010. These are individual demonstrations.")
    y=p.para(y+12,"Try the height slider in <b>height.html</b>. At 12 cm both copies get the same input and their tracks match exactly. At 40 cm, use <b>Same height, false reading</b> and <b>First hit</b>. The next question is how often the better reading helps across fresh starts.")
    p.end()



BODY={"cat":"Cat","walk":"Biped"}
ROLE={"race":"Race","teach":"Height"}
WEATHER={"earth":"Earth","moon":"Moon","ice":"Ice","leg":"Weak leg","mix":"Medley"}


def summary_card(p,events,n):
    p.index+=1
    p.c.bookmarkPage(str(p.index))
    p.c.addOutlineEntry("How high is high enough?",str(p.index))
    p.box(0,0,W,H,NAVY)
    p.brand(M,34,1.14,True)
    p.text(W-M,51,"SPECIALIST EVENTS",11,SLANT,GOLD,1)
    p.text(M,116,"How high is high enough?",40,HEAVY,PAPER,w=CW)
    p.para(135,"A runner sees a hurdle. Does it change the jump, and does the change help? "
           "We trained two simulated runners on solid hurdles, then gave each the wrong reading.",pt=14.1,lead=18.4,col=MUTE)
    y=p.image(202,FILM/"height-gauge-81001-0596.jpg")
    p.text(M,y+17,"ONE CAT, THREE HEIGHTS     /     STANDARD FILMED START 81001",9.7,HEAVY,GOLD)
    y=p.para(y+29,"Each lane freezes at its own peak. The lift changes visibly. A single beautiful jump "
             "can still mislead, so the comparisons that follow use new starts and count every failure.",pt=11.6,lead=15.8,col=MUTE)
    p.line(M,y+24,W-M,y+24,GREY)
    def race(t):
        return find(events,task=t,level="high",label="race")
    items=[(val(race("cat"),"jumps"),"CAT  /  JUMPS OF 7",CYAN),
           (val(race("walk"),"jumps"),"BIPED  /  JUMPS OF 7",ORANGE),
           (val(find(events,task="pool",label="lane2"),"metres")+" m","SWIM  /  BODY TRAVEL",VIOLET)]
    for i,(score,label,col) in enumerate(items):
        x=M+CW*i/3
        p.text(x,y+72,score,30,SLANT,col)
        p.text(x,y+92,label,9.4,HEAVY,PAPER)
    p.para(y+116,f"Means across {n} paired 20-second races. The jumping scores use high courses with seven "
           "solid barriers, 30 to 42 cm tall. The body travel score uses the selected lane swimmer.",pt=10.6,lead=14.3,col=MUTE)
    p.para(741,"Also inside    /    Bipeds on the Moon, ice and a weakened leg    ·    Swimming rewards    ·    Live lab",
           font=BOLD,pt=10.4,col=GOLD)
    p.end(True)


def hurdle_page(p,events,diffs,base,n):
    y=p.begin("Results   /   High hurdles","How many jumps actually count?",
        f"Each entrant faced the same {n} courses with seven high hurdles. We selected race and height "
        "specialists separately, before running these races.")
    cells=[]
    for task,labels in [("cat",["Blitz","Atlas","Jolt","race","teach","raceLowCue","raceFixed","raceTall"]),
                        ("walk",["Walker","race","teach","raceLowCue","raceFixed","raceTall"])]:
        for tag in labels:
            r=find(events,task=task,label=tag,level="high")
            name={"race":"Race specialist","teach":"Height specialist","Walker":"Stride","raceFixed":"Race • fixed 26","raceTall":"Race • fixed 40","raceLowCue":"Race • fixed 12"}.get(tag,tag)
            cells.append([BODY[task]+"  /  "+name,val(r,"jumps"),val(r,"clean"),val(r,"hits"),
                          pct(r["all_jumps"]),pct(r["finish"]),val(r,"metres",1)])
    y=p.table(y,["Policy","Jump","Clean","Hit","All seven","Finish","Metres"],cells,
              [159,52,52,45,75,64,68],pt=10.1,step=19.25,emph=(3,9))
    y=p.note(y+6,"Jump, clean and hit are counts per race. All seven also requires finishing. Cats have no early fall termination. Fixed readings keep the race policy and barriers identical. Only the reported height changes to 12, 26 or 40 cm.")
    y=p.heading(y+13,"Where do the jumps disappear?")
    start=M+119
    w=(CW-119)/7
    for j in range(7):
        p.text(start+(j+.5)*w,y+10,"Bar "+str(j+1),9.6,BOLD,GREY,.5)
    for i,(task,tag) in enumerate((("cat","race"),("cat","teach"),("walk","race"),("walk","teach"))):
        data=read(base/task/"bars.csv")
        selected=[r for r in data if r["level"]=="high" and r["label"]==tag]
        top=y+17+i*21
        p.text(M,top+14,BODY[task]+"  /  "+ROLE[tag],10.2,HEAVY,INK)
        for j in range(7):
            part=[r for r in selected if int(r["bar"])==j+1]
            assert len(part)==n
            count=sum(int(r["jump"]) for r in part)
            v=count/n
            p.box(start+j*w,top,w-2,19,BLUE if v>=.75 else "#91DDF4" if v>=.5 else "#D3EAF3" if v>=.25 else PALE)
            p.text(start+(j+.5)*w-1,top+13,pct(v),10,HEAVY,PAPER if v>=.75 else INK,.5)
    y=p.note(y+108,"Each percentage uses the entire set of starts, including the athletes that fell or ran out of time. The last obstacle is at 68 to 72 m. Even a steady pace of 3 m/s is too slow to reach it in 20 seconds.")
    def gain(task,target):
        r=find(diffs,task=task,event="high",runner="race",control=target,metric="jumps")
        return signed(r["difference"],2)+" (SE "+val(r,"se")+")"
    y=p.callout(y+13,"Accurate readings helped most against a constant 12 cm",
         "Extra jumps from true readings compared with 12, 26 and 40 cm, in that order. "
         "Cat "+", ".join(gain("cat",c) for c in ("raceLowCue","raceFixed","raceTall"))+
         ". Biped "+", ".join(gain("walk",c) for c in ("raceLowCue","raceFixed","raceTall"))+
         ". Paired SE measures variation over starts for one frozen runner.")
    p.end()


def readout(p,cues,response,n):
    y=p.begin("Results   /   Same approach","Would a false reading change the result?",
        "First disable one obstacle while keeping the sensor on. An increase in floor gap here cannot come from bouncing off the bar. "
        "Then restore the same 40 cm solid box in both trials. Only the reading changes.")
    roles=[(t,a) for t in BODY for a in ROLE]
    lines=[]
    for task,tag in roles:
        r=find(cues,gate=1,task=task,label=tag,subset="all")
        lines.append([BODY[task]+" / "+ROLE[tag],val(r,"mark12_gap_cm",1),val(r,"mark26_gap_cm",1),
                  val(r,"mark40_gap_cm",1),signed(r["gap_cm"]),val(r,"gap_cm_se",1),r["control_response"]])
    y=p.table(y,["Marker trial","12 cm","26 cm","40 cm","Change","SE","Acts"],lines,
              [128,64,64,64,70,57,68],step=23,emph=(1,3))
    y=p.note(y+6,"Means in centimetres. For each reading take the maximum of the lowest point of the body within one metre of the marker. A missed window contributes zero. Change = 40 minus 12. Acts counts starts where a motor command changed before the first possible impact in the solid-bar pair.")
    y=p.heading(y+15,"The useful part of the response")
    body=[]
    for task,tag in roles:
        r=find(cues,gate=1,task=task,label=tag,subset="all")
        def num(c):
            return str(round(float(r[c])*n))
        win,loss=map(int,(r["benefit_positive"],r["benefit_negative"]))
        body.append([BODY[task]+" / "+ROLE[tag],num("high_jump"),num("fixedHigh_jump"),num("under_jump"),
                     str(win),str(loss),str(n-win-loss),signed((win-loss)*100/n,0)])
    y=p.table(y,["40 cm solid","True","Told 26","Told 12","Help","Hurt","Tie","Net pp"],body,
              [115,52,64,66,48,47,47,64],step=23,emph=(1,3))
    y=p.note(y+6,f"First three numbers count verified jumps in {n} races. Help means the correct reading succeeded where the 12 cm reading failed. Hurt means the reverse. Ties include joint failures. The net difference is in percentage points.")
    y=p.heading(y+15,"A high average can hide inconsistent behaviour")
    body=[]
    for task,tag in roles:
        r=find(response,task=task,label=tag)
        body.append([BODY[task]+" / "+ROLE[tag],r["all_cross"],r["one_cm_up"],r["one_cm_down"],
                    r["actual12"],r["actual26"],r["actual40"],r["all_jumps"],r["demonstration"]])
    y=p.table(y,["Three readings","Cross","Up","Down","12","26","40","All 3","Both"],body,
              [126,55,45,52,46,46,46,50,49],step=22,emph=(1,3))
    p.note(y+7,"Cross counts all three marker crossings. Up requires at least 1 cm more peak gap at both increases in the reading. Down counts the reverse. All 3 means verified jumps at all three real heights. Both requires those three jumps, all three marker crossings and both 1 cm increases on the same start.")
    p.end()



def other_heights(p,cues,response,events,n):
    y=p.begin("Results   /   Transfer","What happens at the next hurdle?",
        "A first jump begins after a flat approach. Later jumps begin with the history of earlier landings. "
        "Keep the earlier layout fixed and change only the third or fifth hurdle, on separate replays.")
    rows=[]
    for task in BODY:
        for gate in (1,3,5):
            r=find(cues,gate=gate,task=task,label="teach",subset="all")
            seen=find(cues,gate=gate,task=task,label="teach",subset="observed")
            observed=int(seen["n"])
            def show(k,m=1.,prec=1):
                return signed(float(seen[k])*m,prec) if observed else "—"
            rows.append([BODY[task]+"  /  "+str(gate),str(observed),str(r["control_response"]),
                         signed(r["gap_cm"]),show("gap_cm"),signed(float(r["benefit"])*100,0),show("benefit",100)])
    y=p.table(y,["Height policy","Saw it","Acted","Lift, all","Lift, seen","pp, all","pp, seen"],rows,
              [104,60,60,70,73,68,80],step=21.5,emph=(0,3))
    y=p.note(y+6,"Saw it counts entries into sensor range. Acted counts pre-contact command changes. Lift is the marker effect in cm. The solid-bar advantage in percentage points (pp) compares the two readings on the same 40 cm box. Seen uses only the starts where the cue appeared. An unseen cue has zero effect in the all-start average.")
    y=p.heading(y+14,"Changing the whole course")
    grid=[]
    for t in BODY:
        for tag in ROLE:
            result=[find(events,task=t,level=k,label=tag) for k in ("low","varied","high","tower")]
            grid.append([BODY[t]+"  /  "+ROLE[tag]]+[val(r,"jumps") for r in result])
    y=p.table(y,["Jumps out of 7","5–12 cm","10–42 cm","30–42 cm","45–55 cm"],grid,[135,86,96,96,102],step=21.5)
    y=p.note(y+6,"Every bar is active. Each column gives the range for that course. The extra-high track is a stress test. "
             "Scores on different courses combine height, earlier impacts, time in the race and speed.")
    y=p.heading(y+15,"When both real jumps work")
    body=[]
    for t in BODY:
        for tag in ROLE:
            r=find(response,task=t,label=tag)
            def d(k,multiplier=1.,places=1):
                return signed(float(r[k])*multiplier,places) if int(r["both_jumps"]) else "—"
            body.append([BODY[t]+"  /  "+ROLE[tag],str(r["both_jumps"])+f" of {n}",d("height_cm"),
                         d("flight_s",1000,0),d("takeoff_cm")])
    y=p.table(y,["High minus low","Both jumps","Peak gap cm","Flight ms","Take-off cm"],body,[139,79,104,88,105],step=21.5)
    p.note(y+6,"Here both physical jumps were verified, one at 40 cm and one at 12 cm. Positive take-off means farther before the bar. These motion differences describe selected successes. Counting only these would discard the impacts that make a correct reading valuable.")
    p.end()


def trace(p,x,y,w,h,series,labels,top,marker=False):
    """Line plots share scales across bodies. X is the height reported by the gauge."""
    x0=x+24
    ww=w-31
    yy=lambda v:y+h-10-(h-18)*float(v)/top
    xx=lambda v:x0+(int(v)-10)*ww/32
    for v in (0,top/2,top):
        p.line(x0,yy(v),x0+ww,yy(v),QUIET,1.)
        p.text(x0-5,yy(v)+3,f"{v:g}",8.8,BOLD,GREY,1)
    for v in [10,18,26,34,42]:
        p.text(xx(v),y+h+2,v,8.8,BOLD,GREY,.5)
    if marker:
        p.line(xx(10),yy(10),xx(42),yy(42),MUTE,1.4,[3,2])
    for col,colour in labels:
        points=[(xx(row["h"]),yy(row[col])) for row in series]
        for a,b in zip(points,points[1:]):
            p.line(*a,*b,colour,1.55)
        for a,b in points:
            p.circle(a,b,1.45,colour)


def fine(p,table):
    y=p.begin("Results   /   Height sweep","Can we turn the dial one centimetre?",
        "Three heights leave room for a lucky alignment with the stride. Sweep every integer height from 10 to 42 cm. "
        "Use a separate group of 24 starts, identical at every point. Only the first obstacle changes.")
    seq={}
    for t in BODY:
        for tag in ROLE:
            part=sorted((r for r in table if r["task"]==t and r["role"]==tag),key=lambda r:int(r["h"]))
            seq[t,tag]=[dict(r,true_pct=100*int(r["jumps"])/int(r["n"]),fixed_pct=100*int(r["fixed"])/int(r["n"])) for r in part]
    top=max(50,10*int(1+max(float(r["marker_cm"]) for r in table)/10))
    w=(CW-23)/2
    for i,(t,body) in enumerate(BODY.items()):
        X=M+i*(w+23)
        p.text(X,y+12,body+"  /  Height specialist",13.3,HEAVY,NAVY)
        p.text(X,y+34,"Peak floor gap without contact (cm)",10.6,BOLD,BLUE)
        trace(p,X,y+42,w,120,seq[t,"teach"],[("marker_cm",BLUE)],top,True)
        p.text(X+w/2,y+181,"Sensor reading (cm)",9.4,BOLD,GREY,.5)
        p.text(X,y+210,"Verified jumps on a solid hurdle (%)",10.6,BOLD,INK)
        trace(p,X,y+218,w,120,seq[t,"teach"],[("fixed_pct",RUST),("true_pct",BLUE)],100)
        p.text(X+w/2,y+357,"Physical height (cm)",9.4,BOLD,GREY,.5)
    y+=383
    for i,(label,col) in enumerate([("Accurate reading",BLUE),("Constant 12 cm",RUST),("Gap = reported height",GREY)]):
        x=M+5+i*166
        p.line(x,y-3,x+19,y-3,col,2 if i<2 else 1.3,None if i<2 else [3,2])
        p.text(x+26,y,label,9.7,BOLD,col)
    y=p.note(y+12,"The gap above the ground is measured before the torso first exits the marker window. "
             "The dashed reference shows equal numerical heights. The two feet can pass at different times, so this is not a success threshold. "
             "In the lower charts overlapping lines mean identical success rates.")
    y=p.heading(y+14,"At 40 cm on these same starts")
    a=[]
    for t in BODY:
        for tag in ROLE:
            r=find(seq[t,tag],h=40)
            a.append([BODY[t]+" / "+ROLE[tag],signed(r["change_cm"]),val(r,"change_se",1),
                      r["jumps"],r["fixed"],r["rescued"],r["lost"]])
    y=p.table(y,["Policy","Lift cm","SE","True","Told 12","Help","Hurt"],a,[135,73,52,63,66,63,63],step=19.9,emph=(1,3))
    p.note(y+7,"One paired contrast per start. The 33 heights are correlated, giving 24 distinct starting states. "
               "Use height.html for the full curves for both roles, individual counts and one standard error of the marker means.")
    p.end()



def matched_cat(p,pairs,seed_means,cues):
    y=p.begin("Controls   /   Same practice budget","Does the height sensor earn its keep?",
        "A runner could use range alone and jump as high as possible every time. We also trained cats with the height fixed at 26 cm or both approach signals blank. The real obstacles still changed.")
    y=p.heading(y,"Start from a sprinter with no hurdle practice")
    def line(kind,control,level,tag):
        row=find(seed_means,task="cat",level=level,treatment=kind,control=control,metric="jumps")
        rr=[r for r in pairs if r["task"]=="cat" and r["metric"]=="jumps" and r["treatment"]==kind
            and r["control"]==control and r["level"]==level]
        assert len(rr)==int(row["n_seeds"])==3
        return [tag]+[signed(find(rr,index=i)["difference"],2) for i in range(3)]+[
            signed(row["difference"],2),val(row,"training_sd")]
    table=[line("read",c,h,title+"  /  "+h) for c,title in (("range","Range"),("blank","Blind"))
           for h in ("high","varied","low")]
    heads=["Control  /  Course","Run 1","Run 2","Run 3","Mean","SD"]
    widths=[147,73,72,72,82,69]
    y=p.table(y,heads,table,widths,step=20.7,emph=(0,3))
    y=p.note(y+6,"Difference in verified jumps per seven-bar race, accurate height minus control. Each cell averages over the same starts. SD measures spread across three paired training seeds. Run 1 prompted the repeats. It was already a promising screen when the control plan was written.")
    y=p.para(y+13,"Each continuation in this first comparison used 1,280 batches of 2,048 new decisions starting from Blitz. "
          "Within a pair, the initial network, optimizer settings and training seed agree. Policies can take different paths and end practice bouts at different times, so the number of physical encounters can differ.")
    y=p.heading(y+14,"What if both cats learned with real heights earlier?")
    table=[line("laterread",c,h,title+"  /  "+h) for c,title in (("laterrange","Range"),("laterordinary","No precision"))
           for h in ("high","varied")]
    y=p.table(y,heads,table,widths,step=20.7,emph=(0,2))
    y=p.note(y+6,"Three further continuation seeds, 768 batches each. Range fixes the height during this continuation. No precision removes only the extra reward for economical clearance. A positive difference favours the accurate, precision-rewarded version.")
    # Controllers used for timing, margin and ordering analyses do see height.
    # Only the two explicit range-only controls should have an exact null effect.
    controls=[r for r in cues if r["subset"]=="all" and r["gate"]=="1" and r["label"]=="range"]
    assert sorted((r["task"],r["source"]) for r in controls)==[
        ("cat","matchedcat/range0/1280"),("walk","timing/fixed/1536")]
    assert all(float(r["gap_cm"])==0 and float(r["benefit"])==0 and int(r["control_response"])==0 for r in controls)
    y=p.callout(y+14,"Could the measurement pipeline itself produce a height effect?",
        f"Each of {len(controls)} negative-control policies lacks a changing height input. Switching the reported height alone changed no "
        "pre-impact command and no high-bar verdict. The two marker trajectories also matched exactly. This checks the probe. It cannot rule out selection bias in choosing a showcase policy.")
    p.end()


def swim_page(p,events,seeds,pairs):
    y=p.begin("Results   /   Freestyle","Which part of a swimmer wins?",
        "The simulated swimmer has three links and two powered joints. Bending can move its reference point forward while the whole robot barely travels. Every lane is scored by the centre of mass (COM).")
    bottom=p.image(y,FILM/"race-pool-0702.jpg",w=285)
    x=M+301
    y0=p.para(y,"<b>White marks the torso origin.</b> Gold marks the whole-body centre. A speed reward can pay for the motion of either point. "
         "Both versions subtract 0.0001 times squared motor effort. The lane version also charges 0.07 times squared lateral displacement.",x,CW-301,10.9,14.2)
    p.para(y0+8,"The 81001 film shows a single start. The table averages all comparison starts.",x,CW-301,10.,13.3,GREY)
    y=p.heading(bottom+14,"Three entrants and an extra-practice control")
    names=(("old point","Point  /  root reward"),("old body","Centre  /  COM reward"),
           ("longer","Centre  /  further practice"),("lane2","Surge  /  COM + lane cost"))
    rows=[]
    for tag,desc in names:
        r=find(events,task="pool",label=tag)
        rows.append([desc,val(r,"metres",3),val(r,"root",3),signed(r["root_bias"],3),val(r,"rms_drift",3)])
    y=p.table(y,["Policy","Body m","Root m","Root − body","Drift m"],rows,[182,78,75,98,82],step=21,emph=(3,))
    y=p.note(y+6,"Drift is the RMS lateral deviation within each race, then averaged across races. The camera centres each lane for readability. Surge was selected among five runs by body displacement minus RMS drift on 24 development starts. The historical pilots have different training budgets.")
    y=p.heading(y+13,"Change one reward term at a time")
    rows=[]
    for tag,label in (("velocity","COM vs root"),("lane","Cost vs free")):
        for metric,term in (("metres","body"),("rms_drift","drift")):
            r=find(seeds,task="pool",treatment=tag,metric=metric)
            block=[v for v in pairs if v["task"]=="pool" and v["treatment"]==tag and v["metric"]==metric]
            assert len(block)==int(r["n_seeds"])==5
            rows.append([label+"  /  "+term]+[signed(find(block,index=i)["difference"],2) for i in range(5)]+[
                 signed(r["difference"],2),val(r,"training_sd",2)])
    y=p.table(y,["Difference in m","Run 1","Run 2","Run 3","Run 4","Run 5","Mean","SD"],rows,
              [144,52,52,52,52,52,60,51],pt=10.1,step=20.3,emph=(0,3))
    p.note(y+6,"Five paired training seeds per contrast, each using 640 batches of 2,048 actions. The first pair uses the same basic inputs. The second pair gives both policies heading and lateral position. Positive body differences and negative drift differences favour the first method. SD is across training pairs.")
    p.end()



def worlds_page(p,events,paired,n):
    y=p.begin("Results   /   Four changes","Can the biped stay on its feet?",
        "Run every athlete from the same start for 20 seconds. Finishing comes first, then distance. A separate gait goal asks whether a survivor still covers ground using both legs.")
    def trio(r):
        return f"{pct(r['finish'])}   /   {float(r['metres']):.1f}"
    cells=[]
    for event in WEATHER:
        line=[WEATHER[event]]
        for label in ("Walker","flat","common","special","silent"):
            g=[r for r in events if r["event"]==event and r["label"]==label]
            line.append(trio(g[0]) if g else "—")
        cells.append(line)
    y=p.table(y,["Finish / m","Stride","More Earth","Shared","Specialist","No alert"],cells,
              [84,85,89,87,88,87],pt=9.9,step=22.5)
    y=p.note(y+6,"Finish rate and mean metres. Stride is the original flat runner. More Earth continued on Earth after earlier mixed practice. Shared uses one checkpoint for all five races. Each changing race also has a dedicated specialist. No alert mutes just the public warning in the same specialist.")
    y=p.heading(y+14,"Speed, survival and alternating steps")
    rows=[]
    for event in list(WEATHER)[1:]:
        r=find(events,task="physics",label="special",event=event)
        d=find(paired,task="physics",runner="special",control="common",event=event,metric="finish")
        rows.append([WEATHER[event],val(r,"seconds",1),val(r,"changes",1),val(r,"late",1),pct(r["goal"]),
                     signed(100*float(d["difference"]),0),val(dict(se=100*float(d["se"])),"se",1)])
    y=p.table(y,["Specialist","Time s","Leads","Late","Strict","vs shared pp","SE pp"],
              rows,[106,62,60,53,64,92,73],step=21.7)
    y=p.note(y+6,"The last two columns use paired finish differences in percentage points. The strict goal needs 20 s, 50 m, at least 20 changes in the loaded leading foot and four in the last five seconds. Count a lead when one foot is at least 10 cm ahead, bearing at least 10% of current weight while the other bears less.")
    y=p.heading(y+15,"What happens when conditions return to Earth?")
    rows=[]
    for ev in ["moon","ice","leg"]:
        r=find(events,task="physics",label="special",event=ev)
        x=lambda t:float(r["x"+str(t)])
        split=[x(5),x(12)-x(5),x(14)-x(12),x(20)-x(14)]
        assert abs(split[2]-float(r["post2"]))<1.e-9
        rows.append([WEATHER[ev]]+[f"{s:.2f}" for s in split]+[val(r,"metres")])
    y=p.table(y,["Metres","0–5 s","5–12 s","12–14 s","14–20 s","Total"],rows,
              [120,77,82,82,82,72],step=20.8)
    p.note(y+7,"Recovery distance = x(14 s) − x(12 s). Include all starts and freeze the position after a fall. "
               "Moon uses 25% gravity. Ice uses 5% sliding friction. Weak leg uses 35% drive at the left hip, knee and ankle. "
               f"In the medley, Earth returns at 15 s. The specialist averaged {val(find(events,task='physics',label='special',event='mix'),'post2')} m from 15 to 17 s.")
    p.end()


def signals(p,events,endpoints,ev_still):
    y=p.begin("Controls   /   Advance information","Does a warning help?",
        "A specialist can receive a two-second countdown to the next scheduled change. Silencing it at test time checks reliance. A second experiment compares training with and without the signal.")
    bottom=p.image(y,ev_still,w=292)
    x=M+307
    a=find(events,task="physics",label="special",event="mix")
    pos=[0.]+[float(a["x"+str(t)]) for t in (5,10,15,20)]
    p.text(x,y+13,"Medley specialist",13.5,HEAVY,NAVY)
    for j,tag in enumerate(("Earth","Moon","Ice","Earth again")):
        top=y+23+j*24
        p.line(x,top,W-M,top)
        p.text(x,top+16,tag,10.8,BOLD,GREY)
        p.text(W-M,top+16,f"{pos[j+1]-pos[j]:.2f} m",11,HEAVY,BLUE,1)
    p.para(y+125,"Mean progress in each five-second leg. The film uses start 81001.",x,CW-307,10.3,13.7,GREY)
    y=p.heading(bottom+15,"Train two controllers from the same weights")
    rows=[]
    for ev in list(WEATHER)[1:]:
        def get(name):
            return find(endpoints,event=ev,task="physics",metric=name,setting="disabled_warning")
        r=get("finish")
        d=get("metres")
        g=get("goal")
        rows.append([WEATHER[ev],pct(r["a"]),pct(r["b"]),signed(float(r["difference"])*100,0),
                 val(d,"a",1),val(d,"b",1),pct(g["a"]),pct(g["b"])])
    y=p.table(y,["Event","On","Off","Net pp","On m","Off m","Strict on","Strict off"],rows,
              [93,53,52,60,57,58,70,72],step=21.5)
    y=p.note(y+7,"On and off are completion percentages, with their difference in percentage points. The other columns compare distance and the strict gait goal. Endpoints use 1,408 updates and one training seed per event. The chosen competitors on the previous page may have different training histories.")
    y=p.para(y+12,"Both policies get the actual current world, the same countdown to the race finish and a mixture of ordinary and earlier practice changes. In one policy only, the eight future-world channels stay at zero throughout practice and testing. Different survival times can change how many switches are experienced.")
    p.callout(y+15,"Where the conclusion stops",
        "Time remaining can itself predict a regular change. These trials do not separate memorizing a schedule from rapid reaction. The result at a fixed endpoint concerns the complete training procedure. The silent replay of an alerted finalist tests a different question with one set of weights.")
    p.end()



def examples(p,cues,response,preview=False):
    y=p.begin("Inside the replay","Take the bar away",
        "At the first reading, the two copies have identical positions and velocities. Both continue on a flat track. Orange sees 12 cm. Blue sees 40 cm. There is no hurdle to push against.")
    lanes=[]
    pairs=[]
    for i,(task,word) in enumerate((("cat","Cat"),("walk","Biped"))):
        d=load(ROOT/f"films/marker-{task}.json")["data"]
        tick=d["bounds"][1]
        r,s=d["branches"]
        assert d["key"]==81001 and r["pre"]==s["pre"]
        x=M+(CW+10)/2*i
        bottom=p.image(y,FILM/f"marker-{task}-{tick:04d}.jpg",x=x,w=(CW-10)/2)
        p.text(x,bottom+15,word+"   /   "+d["source"],10.5,HEAVY,NAVY)
        low,high=[float(row["peak_gap"])*100 for row in (r,s)]
        p.text(x,bottom+31,f"Peaks of {low:.1f} and {high:.1f} cm on start 81001",10.4,BOLD,BLUE)
        z=find(cues,task=task,label="film",gate=1,subset="all")
        assert z["source"]==d["source"]
        n=int(z["n"])
        if not preview:
            assert n==100
        wins=int(z["benefit_positive"])
        losses=int(z["benefit_negative"])
        pairs.append([word,str(n),round(n*float(z["high_jump"])),round(n*float(z["under_jump"])),
                      wins,losses,n-wins-losses,signed(100*float(z["benefit"]))])
        g=find(response,task=task,label="film")
        lanes.append([word,val(z,"mark12_gap_cm",1),val(z,"mark26_gap_cm",1),val(z,"mark40_gap_cm",1),
                      signed(z["gap_cm"]),val(z,"gap_cm_se",1),g["one_cm_up"],g["all_jumps"]])
    y=p.note(bottom+42,"The frame shows one instant, when blue reaches the marker. The peaks below each image are maxima at potentially different times. Neither flat-track replay earns jump credit.")
    y=p.heading(y+14,"How typical was this demonstration?")
    y=p.para(y,"Replay both filmed controllers on each new start. Measure the peak gap from the lowest body point to the floor within a metre of the marker. Compare 40 against 12 cm, keeping all starts. Give a missed window a gap of zero.")
    y=p.table(y+11,["No box","12 cm","26 cm","40 cm","Change","SE","Rising","All 3"],lanes,
              [79,64,64,64,68,47,63,56],step=22)
    y=p.note(y+6,"Gaps and paired change in centimetres. SE measures variation across starts. Rising counts two successive increases of at least 1 cm. All 3 counts starts with three verified jumps after restoring each real box at its correctly reported height.")
    y=p.heading(y+15,"Would a bad reading cost a real jump?")
    y=p.table(y,["40 cm box","Starts","True","Told 12","Help","Hurt","Tied","Net pp"],pairs,
              [98,60,55,66,59,55,55,65],step=22)
    y=p.note(y+6,"Help counts starts where only the true reading led to a verified jump. Hurt counts the reverse. Net pp gives the difference in percentage points between jump rates. Ties can be two misses or two successes.")
    p.callout(y+11,"Two checks on the filmed policies",
        "The flat track isolates a response to the cue. A solid obstacle tests its usefulness. The separate selection process can yield different policies for the race and the height demonstration.")
    p.end()



def alignment_page(p,stats,cues,n):
    y=p.begin("A different response","A higher jump can come too late",
        "A fast biped improved its success in an early check with almost no change in mean peak gap. Does it have more room under its feet when its torso reaches the obstacle?")
    bottom=p.image(y,FILM/"timing-1005.jpg",w=286)
    x=M+301
    p.text(x,y+14,"A selected case on start 91012",13.1,HEAVY,NAVY)
    p.para(y+25,"Without a bar, orange peaked at 74.4 cm and blue at 72.7 cm. At the line, orange still touched the floor. Blue had a 17.9 cm gap. Both of its feet were still behind the marker.",x,CW-301,10.7,14.,limit=bottom-33)
    p.para(bottom-45,"With the bar in place, orange hit it. Blue cleared it with 5.1 cm to spare at the closest sampled pose.",x,CW-301,10.6,14.,font=BOLD,limit=bottom+4)
    y=p.note(bottom+7,"The film uses reserve/again/384. The first hit occurs at 4.220 s. At 4.278 s blue’s feet are still rising. The measured 5.1 cm is distance to the actual obstacle, which depends on horizontal position too.")
    y=p.heading(y+15,"Where did the extra crossing gap come from?")
    y=p.para(y,"Measure peak gap <b>P</b> and gap at the first torso crossing <b>C</b>, both above a flat track. The shortfall <b>L = P − C</b> is the height missing at the line. A smaller shortfall means more of the peak was available at that instant.")
    y+=10
    p.box(M,y,CW,39,NAVY)
    p.text(W/2,y+25,"C40 − C12   =   (P40 − P12)   +   (L12 − L40)",14.5,HEAVY,PAPER,.5)
    y=p.heading(y+54,"Identical approaches under 12 and 40 cm readings")
    order=[("walk","timing","Fast biped"),("walk","race","Biped race"),("walk","teach","Biped height"),
           ("cat","race","Cat race"),("cat","teach","Cat height")]
    body=[]
    for task,tag,word in order:
        r=find(stats,task=task,label=tag,subset="bothCross")
        body.append([word,r["n"],signed(r["change"]),signed(r["peak_change"]),signed(r["alignment"]),
                     r["lower_better"],signed(r["nearer_ms"],0) if r["nearer_ms"] else "–"])
    y=p.table(y,["Both crossed","Pairs","At line","Peak","Shortfall cut","Reversals","ms closer"],body,
              [103,48,62,61,89,76,76],step=21,emph=(0,))
    y=p.note(y+6,"Centimetres on pairs with both crossings. At line equals peak change plus the reduction in shortfall, before rounding. A reversal means less peak height but more clearance at the line. The last column gives the reduction in absolute time from peak to crossing when both peaks are positive. Positive means closer.")
    fast=find(cues,task="walk",label="timing",gate=1,subset="all")
    r=find(stats,task="walk",label="timing",subset="all")
    text=(f"Across all {n} starts the fast biped changed its peak gap by {signed(r['peak_change'])} cm and its gap at the marker by {signed(r['change'])} cm. "
          f"It verified {round(n*float(fast['high_jump']))} jumps at 40 cm when correctly informed and {round(n*float(fast['under_jump']))} when told 12 cm. "
          "A change in speed, foot placement or posture can also change the shortfall. The identity alone cannot identify the cause.")
    p.callout(y+12,"What the paired tests can tell us",text)
    p.end()



def resolution(p,solid,sensitivity):
    y=p.begin("Physics checks","How solid is solid?",
        "A drawing can hide contact. We reconstructed every capsule from the body transforms in a separate model and checked its distance to each solid bar at every recorded integration step.")
    order=list((t,r,BODY[t]+" / "+ROLE[r]) for t in BODY for r in ROLE)
    lines=[]
    for task,role,name in order:
        r=find(solid,task=task,label=role)
        assert int(r["jump_overlap"])==0
        lines.append([name,r["jumps"],r["jump_overlap"],val(r,"closest_jump_mm",1),val(r,"median_jump_mm",1),
                      r["solid_contacts"],val(r,"median_max_mm",1)])
    y=p.table(y,["High races","Jumps","Overlap","Nearest","Median","Hits","Floor"],lines,
              [115,63,67,69,66,54,65],step=22)
    y=p.note(y+6,"Overlap counts credited jumps with a geometric intersection. Nearest and median are capsule-to-bar distances in millimetres among those jumps. Hits are all touched hurdles. Floor is the median of the greatest depth below track level per race, also in millimetres.")
    y=p.heading(y+16,"Why does a foot sometimes sink into the track?")
    y=p.para(y,"These simulators model compliant contacts. The lowest part of a capsule can sink below the nominal floor before returning upward. We kept the baseline material and solver settings. The videos preserve the poses. The floor gap display treats negative distances as zero.")
    y=p.heading(y+16,"What changes when the integration step shrinks?")
    lines=[]
    for task,role,name in order:
        g=[find(sensitivity,task=task,label=role,factor=f) for f in (1,2,4)]
        lines.append([name,*[val(r,"jumps") for r in g],*[pct(r["finish"]) for r in g]])
    y=p.table(y,["Solver step","Full","Half","¼","Full finish","Half finish","¼ finish"],lines,
              [104,53,54,48,82,86,73],step=22,emph=(0,2))
    y=p.note(y+7,"The first three columns show jumps per course. The last three give the fraction still racing at 20 s. The high layouts, weights, initial states and time between control decisions stay fixed on 24 further starts. This check is separate from the competition.")
    y=p.para(y+13,"The cat normally takes 10 ms integration steps and receives actions every 50 ms. The biped uses 2 ms steps inside 8 ms control periods. Halving the time step doubles the number of physical updates. It does not give the agent extra decisions. The base runs must reproduce the ordinary evaluator exactly.")
    p.callout(y+14,"Limits of the check",
        "A contact change can alter later actions and landings. A finer integration is a sensitivity check on the closed-loop race. It cannot prove what happened between two saved poses in the original race or predict what a physical robot would do. See results/checks/ground and results/checks/sensitivity.")
    p.end()


def noise_page(p,logs,endpoints):
    y=p.begin("Exploration and exploitation","How much noise reaches a motor?",
        "Sample actions during learning. Race with the clipped mean. In each of six paired experiments the only initial difference is the Gaussian standard deviation, which PPO can then update.")
    cases=[("bar","Hurdles A","0"),("bar","Hurdles B","1")]+[(e,WEATHER[e],"") for e in list(WEATHER)[1:]]
    rows=[]
    results=[]
    for event,name,k in cases:
        lo,hi=[find(logs,trial="noise/"+event+t+k) for t in ("Low","Wide")]
        assert lo["seed"]==hi["seed"]
        rows.append([name,*[v for key in ("initial","motor_rms","sigma_end") for v in (val(lo,key,3),val(hi,key,3))],
                     pct(lo["during_sat"]),pct(hi["during_sat"])])
        tag="walk" if event=="bar" else "physics"
        er=[r for r in endpoints if r["setting"]=="std" and r["task"]==tag and r["first"].rsplit("/",1)[0]==hi["trial"]
            and r["level"]==("high" if tag=="walk" else "")]
        f=find(er,metric="finish")
        m=find(er,metric="metres")
        c=find(er,metric="jumps" if tag=="walk" else "goal")
        show=lambda field:val(c,field) if tag=="walk" else pct(c[field])
        results.append([name,pct(f["b"]),pct(f["a"]),signed(100*float(f["difference"]),0),
                       val(m,"b",1),val(m,"a",1),show("b"),show("a")])
    y=p.table(y,["Practice","σ low","σ wide","RMS L","RMS W","End L","End W","Sat L","Sat W"],rows,
              [90,50,53,55,55,53,53,49,50],pt=9.7,header_size=8.7,step=20,emph=(0,1))
    y=p.note(y+6,"L and W are smaller and larger initial spreads. RMS is root mean square deviation from deterministic motor delivery on identical pre-training trajectories. End is mean learned standard deviation at the last update. Sat is the fraction of raw motor samples outside the action limits during practice.")
    y=p.heading(y+14,"Same initial means and value predictions")
    y=p.para(y,"The diagnostic takes every tenth decision on eight ordinary starting states per pair. At each measurement, multiply the same 128 standard Gaussian draws by the two spreads. Apply motor limits and any weak drive. A sample beyond a motor limit can leave the actual torque unchanged.")
    y=p.heading(y+14,"Compare the last checkpoints")
    y=p.table(y,["Final test","Fin L","Fin W","Net pp","L m","W m","Other L","Other W"],results,
              [96,56,56,65,55,55,66,66],step=20,pt=10,emph=(0,1))
    y=p.note(y+6,"Finish percentages, wide minus low in percentage points, then metres. The last two columns give mean verified jumps on high courses for hurdles or strict gait success for running. A and B use different continuation seeds from the same parent. The four environments use different parents.")
    p.callout(y+12,"How to interpret the sweep",
        "The budget and seed match within a pair. The sampled actions change the visited states, and falls change the number of episodes. Variation in motor commands does not establish coverage of useful states. There is no universal best spread in this test.")
    p.end()



def decisions_page(p,ledger,events):
    y=p.begin("Experimental design","What did the search cost?",
        "Four decisions shaped each task. Choose what the runner can sense, what earns reward, how long to practise and how to recognize a good attempt. Retain every completed training run, including poor ones.")
    parts=[]
    for name,task in (("Cat hurdles","cat"),("Biped hurdles","walk"),("Swimming","pool"),("Running worlds","physics")):
        prior=[r for r in ledger if r["task"]==task]
        total=lambda f:sum(float(z[f]) for z in prior)
        parts.append([name,len(prior),f'{total("decisions")/1.e6:.1f}',f'{total("periods")/1.e6:.1f}',
                    f'{total("worker_seconds")/3600:.1f}',f'{total("decisions")/total("worker_seconds"):,.0f}'])
    y=p.table(y,["Practice","Runs","Decisions M","Periods M","Hours","Steps/s"],parts,
              [132,50,99,88,68,78],step=24)
    million=sum(int(r["decisions"]) for r in ledger)/1.e6
    y=p.note(y+7,f"{len(ledger)} runs, {million:,.1f} million additional sampled decisions. M denotes millions. A held action can span multiple control periods. Hours sum workers running concurrently and include checkpoint screens. They exclude earlier training, the generation of practice starts, tests and video production.")
    y=p.heading(y+16,"Some athletes had longer careers")
    selected=[]
    for t in BODY:
        for a in ROLE:
            r=find(events,task=t,level="high",label=a)
            selected.append((BODY[t]+" / "+ROLE[a],r["source"]))
    selected.append(("Swimmer",find(events,task="pool",label="lane2")["source"]))
    selected.append(("All worlds",find(events,task="physics",label="common",event="earth")["source"]))
    for ev in list(WEATHER)[1:]:
        selected.append((WEATHER[ev],find(events,task="physics",label="special",event=ev)["source"]))
    lines=[]
    for label,src in selected:
        job,k=src.rsplit("/",1)
        parent=find(ledger,trial=job)
        step=int(parent["decisions"])//int(parent["rounds"])
        add=step*int(k)/1.e6
        prior=(int(parent["ancestry_decisions"])-int(parent["decisions"]))/1.e6
        lines.append([label,src,parent["seed"],f"{prior:.2f}",f"{add:.2f}",f"{prior+add:.2f}"])
    y=p.table(y,["Role","Run / checkpoint","Seed","Prior M","New M","Total M"],lines,
        [106,164,61,62,61,61],left=(0,1),pt=9.6,step=20.3,header_size=9.)
    y=p.note(y+7,"Prior includes the full ancestry up to the exact parent checkpoint. New ends at the selected update. Do not sum these totals across athletes, as they can share weights and parents. The search table counts each extension run once.")
    y=p.heading(y+15,"Why these selections?")
    p.para(y,"Four quick-start scores guided hurdle development. Different checkpoints were then tried on more starts. A final, separate 48-start shortlist used verified high jumps for racers, a useful response at three heights for teaching, and finishes then distance for running. The swimmer was chosen earlier on 24 starts using travel minus sideways drift. Every entrant retained its place on the standard filmed start, even after a fall.",pt=10.7,lead=14.8)
    p.end()


def practice_curves(p,records):
    n=int(records[0]["n"])
    y=p.begin("Learning curves","How the smaller jump emerged",
        f"Both runners begin with a jump that ignores height. Each checkpoint then faces the same {n} starts. The only change between curves is the height reading.")
    for i,(name,task) in enumerate(BODY.items()):
        data=sorted((r for r in records if r["task"]==name),key=lambda r:int(r["updates"]))
        assert all(r["n"]==str(n) for r in data)
        x=M+i*267
        p.text(x,y+14,task+"   /   "+data[-1]["source"].rsplit("/",1)[0],12.3,HEAVY,NAVY)
        yy=lambda v:y+180-float(v)*1.55
        xx=lambda v:x+24+int(v)*207/int(data[-1]["updates"])
        for z in (0,20,40,60,80,100):
            p.line(x+24,yy(z),x+231,yy(z),QUIET)
            p.text(x+19,yy(z)+3,z,8.5,BOLD,GREY,1)
        for k,c in (("c",BLUE),("b",TEAL),("a",RUST)):
            pts=[(xx(r["updates"]),yy(r[k])) for r in data]
            for u,v in zip(pts,pts[1:]):
                p.line(*u,*v,c,1.9)
            for u,v in pts:
                p.circle(u,v,2.3,c)
        for j,r in enumerate(data):
            if j%3==0 and j+2<len(data) or r is data[-1]:
                p.text(xx(r["updates"]),y+193,r["updates"],8.5,BOLD,GREY,.5)
        p.text(x+126,y+212,"PPO updates",9.5,BOLD,GREY,.5)
    y+=226
    for i,(c,k) in enumerate(((RUST,"12 cm reading"),(TEAL,"26 cm reading"),(BLUE,"40 cm reading"))):
        p.circle(M+43+i*160,y,4,c)
        p.text(M+53+i*160,y+3,k,10.1,HEAVY,c)
    y=p.note(y+15,"Mean peak gap under the lowest body part near the disabled first barrier, in centimetres. Each update adds 2,048 actions. Lines join saved checkpoints.")
    y=p.heading(y+15,"Did the new commands still clear the real bars?")
    rows=[]
    for name,task in BODY.items():
        rr=sorted((r for r in records if r["task"]==name),key=lambda r:int(r["updates"]))
        for r in (rr[0],rr[len(rr)//2],rr[-1]):
            rows.append([task,r["updates"],signed(r["increase"]),r["low"],r["mid"],r["high"],
                r["under"],r["up"],r["both"]])
    y=p.table(y,["Body","Update","Lift cm","12","26","40","Told 12","Rise","Both"],rows,
       [66,61,68,47,47,47,67,54,58],pt=10.1,step=20.5,emph=(2,5))
    y=p.note(y+6,"Lift is the marker change from 12 to 40 cm. The three heights count real jumps. Told 12 uses a solid 40 cm box. Rise needs all three marker crossings with increases of at least 1 cm per step. Both also needs three verified jumps.")
    y=p.callout(y+13,"What was learned, and what was protected",
        "Height multiplies a set of ordinary inputs by (0.40 − reading in metres) / 0.30. New coefficients start at zero. The rest of the actor stays fixed. PPO can learn new corrections and a different sampling spread. The 40 cm mean remains identical by construction. A smaller jump on an easy bar does not by itself improve performance.")
    p.note(y+9,"Exploratory selection. See progress.html for start 81001 and results/learning for 92201–92224.")
    p.end()



def formulation(p,events):
    y=p.begin("States, actions and rewards","The finish line and the reward",
        "At each step the network observes the current body and the clock. Six torque commands move the runner, or two bend the swimmer. MuJoCo advances the state. The score is measured independently at the end.")
    y=p.heading(y,"What earns a training reward?")
    y=p.para(y,"<b>Cat.</b> Start with forward displacement. Some settings charge for pitching away from upright. "
              "For hurdles, reward a new clean passage and charge for the first impact with a barrier. "
              "A second signal pays for carrying the body above the bar as it moves forward. Repeated bouncing in place cannot earn that distance credit.")
    y=p.para(y+8,"<b>Biped.</b> Start with forward speed, a survival bonus, a possible fall cost and −0.001 times the squared command norm. "
              "Some settings pay for foot clearance, limit excess height, or defer a bonus until 0.28 s after passage. "
              "In changing worlds, body orientation, vertical motion, speed and angular momentum can enter the cost. A survivor can cover very little ground.")
    y=p.para(y+8,"<b>Swimmer.</b> Reward forward velocity of one reference point or of the centre of mass, minus 0.0001 times squared command norm. "
              "The lane specialist also subtracts 0.07 times squared sideways displacement in metres. The race always measures forward travel of the whole body.")
    y=p.heading(y+14,"Settings actually used for the two hurdle roles")
    lines=[]
    for t in BODY:
        for role in ROLE:
            name=find(events,task=t,level="high",label=role)["source"]
            folder=R/name.rsplit("/",1)[0]
            rec=load(folder/"config.json")
            c=rec["cfg"]
            nums=lambda k:f'{c.get(k,0):g}'
            lines.append([BODY[t]+" / "+ROLE[role],nums("bonus"),nums("hit"),nums("beyond"),
              nums("factor") if "factor" in c else "1",f'{rec["args"]["gamma"]:g}',f'{rec["args"]["gae_lambda"]:g}'])
    y=p.table(y,["Role","Pass","Hit","Later","Scale","γ","λ"],lines,
        [118,67,62,61,76,65,66],pt=10,step=20.5)
    y=p.note(y+5,"Raw coefficients before the final multiplier. Hit is a cost. Later is deferred passage credit. A high pass bonus is measured alongside hundreds of step rewards. γ discounts future rewards and λ sets the decay in advantage estimation. Full recipes are in the saved configuration of each run.")
    y=p.heading(y+14,"What the sensors report")
    y=p.para(y,"The obstacle sensor encodes range with weights on adjacent 40 cm bins. At 3.6 m the runner can read the height. "
              "Some biped trials get range alone out to 6.4 or 9.2 m. Time to the obstacle uses current speed. The runner gets no future poses. "
              "The swimmer can observe heading and drift. Track runners can see gravity, surface friction and left-leg drive. Announced events also have a two-second warning.")
    p.note(y+10,"The learning objective is the expected discounted sum of trial rewards. Finishing, jumping and distance are separate outcomes. Comparing the raw returns across these objectives would be misleading.")
    p.end()


def contrast_detail(rows,trial,met,*,level="high",event=None):
    filtered=[r for r in rows if r["first"].rsplit("/",1)[0]==trial and r["metric"]==met and r["level"]==level]
    if event:
        filtered=[r for r in filtered if r["event"]==event]
    if len(filtered)!=1:
        raise ValueError((trial,met,level,event,len(filtered)))
    return filtered[0]


def optimisation(p,endpoints,ledger):
    y=p.begin("Training experiments","Does a longer memory of reward help?",
        "At 3.5 m/s it takes about a second to reach a hurdle once the height is visible. That is roughly 125 decisions. A landing bonus arrives even later. Can feedback reach the approach?")
    y=p.callout(y,"Two matched experiments with different λ",
        "With γ = 0.998, an error 125 steps later has weight (γλ)<super>125</super>. λ = 0.95 gives about 0.0013. "
        "λ = 0.995 gives about 0.416. A longer window can capture consequences but add variability. This concerns the training estimate. The actor has no recurrent memory.")
    y=p.para(y+11,"Both settings use eight parallel simulations, 512 steps each, a 512-sample minibatch and 1,536 updates. "
        "Only λ changes within each pair. The wider setting also has an earlier distance measurement and a different parent, so the two rows cannot isolate network width.")
    rows=[]
    for title,job in (("128 units","horizon/wide"),("64 units","horizon/fast"),("Fixed gait","preview/align"),
                      ("Free gait","preview/track"),("Small jump","flight/focus"),("Stride","stride/adjust")):
        a=contrast_detail(endpoints,job,"jumps")
        m=contrast_detail(endpoints,job,"metres")
        s=contrast_detail(endpoints,job,"finish")
        rows.append([title,val(a,"a"),val(a,"b"),signed(a["difference"],2),val(a,"se"),
                     pct(s["a"]),pct(s["b"]),signed(m["difference"])])
    y=p.heading(y+14,"Only the last checkpoints, same 100 high courses")
    y=p.table(y,["Setting","A jumps","B jumps","A − B","SE","A fin","B fin","Δ m"],rows,
              [90,68,68,60,53,58,58,60],pt=9.8,step=21.3,emph=(0,1))
    y=p.note(y+6,"Top pair of rows compare a long (A) and short (B) advantage window. Middle rows compare adding a training bonus for entering the 3.6 m zone on the upswing (A) versus zero bonus (B), both with range from 6.4 m. Bottom rows compare reporting height (A) versus a constant 26 cm (B) during practice and testing.")
    y=p.heading(y+14,"What else was varied?")
    jobs=[r for r in ledger if r["task"]=="walk"]
    def limits(k,mult=1):
        xs=[float(r[k])*mult for r in jobs]
        return f"{min(xs):g} to {max(xs):g}"
    y=p.para(y,"Across the biped hurdle trials, the initial learning rate ranged from "+limits("learning_rate")+
             ", the discount from "+limits("discount")+", the PPO clip from "+limits("clip")+
             " and the number of passes over each batch from "+limits("epochs")+". Trials also varied the practice layouts, noise, body measurements, numerical reward units and time between actions.")
    p.note(y+11,"SE uses paired differences over starts. One matched training seed per row. Totals for families with more seeds appear separately. The full endpoint table includes unsuccessful variants. Screening, continuation and reuse of parents preclude a general ranking of hyperparameters.")
    p.end()



def positions(p,table):
    y=p.begin("Diagnostic   /   Distance","How a perfect race can mislead",
        "One practice run ended with seven clean jumps and 77.66 m. Its checkpoint finished none of 48 other high courses. It averaged 1.25 verified jumps. Where did the difference begin?")
    bottom=p.image(y,FILM/"seven-0492.jpg",w=281)
    x=M+295
    p.text(x,y+13,"First bar by distance",12.8,HEAVY,NAVY)
    p.para(y+23,"At 9, 10 and 11 m this biped jumped the first hurdle on all 26 attempts. At 8 and 12 m it missed all 22. But the initial pose and the height changed too.",x,CW-295,10.9,14.7)
    p.para(y+112,"Left, start 90102. Chosen for a rare success after 1,792 updates in reserve/again.",x,CW-295,9.7,13.3,GREY)
    y=p.heading(bottom+16,"Move the same obstacle for the same athlete")
    n=int(table[0]["n"])
    y=p.para(y,f"Use {n} other starting poses at every distance and height. Move only the first collidable box and its sensor. The later hurdles stay put. Half-metre sites fall between the usual course placements.")
    body=[]
    labels=("seven","biped","cat")
    for i in range(9):
        pos=8+i/2
        fields=[]
        for tag in labels:
            a=find(table,label=tag,x=pos)
            assert int(a["n"])==n
            fields.extend([a["low"],a["mid"],a["high"],a["under"]])
        body.append([f"{pos:g} m",*fields])
    y+=10
    for i,(tag,col) in enumerate((("Highlight biped",PLUM),("Height biped",TEAL),("Height cat",BLUE))):
        p.box(M+59+152*i,y,151.6,21,col)
        p.text(M+135+152*i,y+14.1,tag,10.2,HEAVY,PAPER,.5)
    y=p.table(y+21,["Run-up"]+["12","26","40","False"]*3,body,
        [59]+[36,36,36,44]*3,pt=9.4,step=18.6,header_size=8.9)
    y=p.note(y+5,"Verified first jumps. Numbers in the header are real heights in cm. False keeps the 40 cm box and reports 12 cm. The last two athletes are flight/focus/512 and flying/gauge/384. See results/checks/distance for every start.")
    vals=[int(r["high"]) for r in table if r["label"]=="seven"]
    y=p.para(y+12,f"With the same 40 cm reading, the highlight biped’s success ranged from {min(vals)} to {max(vals)} jumps out of {n}, depending on placement. "
               "The approach shapes the body's motion before it can see the height. Repeated layouts from one pose are related trials. Count starting poses separately from trained policies.",pt=10.9,lead=14.8)
    p.end()


def mechanics(p,endpoints,events):
    y=p.begin("Biped   /   Changing conditions","Does limiting rotation help?",
        "During a development medley, some runners survived Moon but lost their balance on ice. Look just after the change. Compare the same information with and without a cost for spinning.")
    y=p.heading(y,"What prompted the test")
    y=p.para(y,"At 10.392 s, 22 eventual finishers had mean absolute angular momentum of 1.93 kg m²/s about the body’s centre of mass. "
             "Five others were still running but would fall before the end. Their mean was 7.18. Four fell within the first two seconds of the ice leg. Another five had already stopped before the measurement.")
    y=p.note(y+6,"Checkpoint physics6/steady/896 on 92001–92032. The apparent difference could simply signal a fall already under way. On a different, ice-only race at 5.392 s the finishers had higher values than the other runners still on the track.")
    y=p.heading(y+16,"Turn that observation into four PPO comparisons")
    y=p.para(y,"Both arms see the same body measurements, including whole-body motion and angular momentum. One also pays c × min(4, (L / 4)²) per decision, before reward scaling. L is the signed angular momentum perpendicular to the plane. Each pair has the same seed and additional training budget.")
    lines=[]
    for key in list(WEATHER)[1:]:
        get=lambda m:contrast_detail(endpoints,"balance/"+key,m,level="",event=key)
        r=get("finish")
        c=load(ROOT/"design"/"balance.json")["balance/"+key]["spin_cost"]
        lines.append([WEATHER[key],f"{c:.2f}",pct(r["a"]),pct(r["b"]),signed(float(r["difference"])*100,0),
                  signed(get("metres")["difference"]),pct(get("goal")["a"]),pct(get("goal")["b"])])
    y=p.table(y+11,["Event","c","Cost","Free","Δ pp","Δ m","Strict C","Strict F"],lines,
          [102,45,56,57,56,60,69,70],step=21.5,pt=10.2)
    y=p.note(y+6,"Finish percentage with cost (C) and without (F), then cost minus free in percentage points and metres. Final columns report strict gait success. Each condition has its own earlier training history. Same 100 starts as the other endpoint tests.")
    y=p.heading(y+15,"What does it take to win Sleepy Leg?")
    lines=[]
    for src in ("physics8/open/2048","physics9/pace/128"):
        r=next(e for e in events if e["task"]=="physics" and e["event"]=="leg" and e["source"]==src)
        lines.append([src,pct(r["finish"]),val(r,"metres"),val(r,"changes",1),pct(r["goal"]),val(r,"post2")])
    y=p.table(y,["Controller","Finish","Metres","Changes","Strict","Recovery m"],lines,[148,68,66,75,57,101],step=21.5)
    p.note(y+8,"These two development candidates illustrate how the ranking can depend on the objective. A lane can finish 20 seconds but cover less than 50 m. Changes counts loaded lead changes. Recovery is distance in the first two seconds after both legs return to full drive.")
    p.end()




def sequence_page(p,series,n):
    y=p.begin("Results   /   High hurdles","Can it keep a streak alive?",
        "A runner can brush one hurdle and still clear the next. A streak ends as soon as a single jump fails. How often can the same athlete put an entire race together?")
    def run(task,role):
        block=sorted([r for r in series if r["level"]=="high" and r["task"]==task and r["label"]==role],key=lambda r:int(r["bar"]))
        assert len(block)==7 and all(int(r["n"])==n for r in block)
        return block
    y=p.heading(y,f"Unbroken sequences remaining, out of {n} starts")
    blue,orange=run("cat","race"),run("walk","race")
    dots=[("Cat",blue,BLUE),("Biped",orange,RUST)]
    for i,(title,block,colour) in enumerate(dots):
        x=M+i*265
        w=250
        p.box(x,y,w,181,PALE)
        p.text(x+14,y+21,title+"   /   Race specialist",11.4,HEAVY,colour)
        for k in range(8):
            prev=x+12
            px=prev+k*29.2
            count=n if not k else int(block[k-1]["streak"])
            bar=98*count/n
            p.box(px,y+148-bar,20,bar,colour)
            p.text(px+10,y+143-bar,str(count),9.4,HEAVY,INK,.5)
            p.text(px+10,y+165,"Start" if not k else str(k),9,MAIN,GREY,.5)
        p.line(x+9,y+148,x+w-9,y+148,GREY)
    y=p.note(y+189,"Horizontal axis gives the number of consecutive verified jumps from the start. Column seven still includes any falls between the seventh landing check and the finish.")
    y=p.heading(y+15,"What broke the sequence first?")
    lines=[]
    for task in ("cat","walk"):
        for role in ("race","teach"):
            block=run(task,role)
            def total(k):
                return sum(int(r[k]) for r in block)
            last=int(block[-1]["streak_and_finish"])
            line=[total(k) for k in ("hit_first","other_pass","incomplete","absent")]
            line.extend([int(block[-1]["streak"])-last,last])
            assert sum(line)==n
            lines.append([BODY[task]+" / "+ROLE[role],*line])
    y=p.table(y,["Athlete","Hit","Passed","Partial","Absent","Late fall","Perfect"],lines,
              [128,54,64,66,64,68,71],pt=10.2,step=21,emph=(0,6))
    y=p.note(y+5,"Hit includes any physical contact at the first missed jump. Passed means clean passage without the required flight or landing. Partial means the torso crossed but the body did not clear. Absent means no crossing and no hit. A late fall occurs only after seven verified jumps.")
    def pieces(b):
        return sum(int(r["jumps"]) for r in b),sum(int(r["streak"]) for r in b)
    ca,cc=pieces(blue)
    wa,wc=pieces(orange)
    y=p.callout(y+14,"Which jumps would a sudden-death rule discard?",
        f"Counting only the initial streak would leave out {ca-cc} of the cat’s {ca} jumps and {wa-wc} of the biped’s {wa}. "
        "The experiment counts every jump. Later bars can be missed because of a loss of speed, an earlier fall, an impact or a difficult landing.")
    p.note(y+10,"Source    /    results/analysis/sequence.csv. The seven hurdles within a race share the same controller and history.")
    p.end()


def time_page(p,checks,endpoints):
    y=p.begin("Training experiments","Does a runner need the clock?",
       "A biped verified the first jump on all 24 screening starts. At the sixth hurdle it made just six attempts and hit all six. Is the countdown useful late in a race?")
    y=p.heading(y,"Change a measurement, keep the race at 20 seconds")
    y=p.para(y,"The ordinary input decreases from 1 to 0. A bounded clock stops decreasing at 0.50 after ten seconds or at 0.75 after five seconds. A constant value of 1 removes all variation. The clock on the stadium board, the motion and the deadline always follow real simulation time.")
    labels=[("horizon/fast/128","Fast"),("stride/adjust/128","Gauge"),("reserve/again/384","Steady"),("reserve/again/1792","Highlight")]
    body=[]
    for name,short in labels:
        cells=[name]
        for level in (0.,.5,.75,1.):
            row=find(checks,source=name,floor=level)
            cells.append(val(row,"jumps")+"  /  "+str(round(float(row["finish"])*int(row["n"]))))
        body.append(cells)
    y=p.table(y+9,["Frozen policy","Full clock","10 s","5 s","Constant"],body,[158,95,87,87,88],step=21,pt=10.6)
    y=p.note(y+6,"Cells give mean verified jumps out of seven, then finishes out of 24. These are exploratory changes to previously trained policies. All use the high course on development starts 92001–92024. Each late change preserves the whole earlier trajectory.")
    y=p.heading(y+17,"Learn and test with the same observation")
    y=p.para(y,"Continue the first three policies in matched pairs. Only the countdown floor changes within each pair. The bounded version retains ten seconds of readings. Compare the last training checkpoints on 100 new courses at each difficulty.")
    lines=[]
    for (_,name),key in zip(labels,("fast","gauge","steady")):
        for level in ("high","varied"):
            row=contrast_detail(endpoints,"clock/"+key,"jumps",level=level)
            f=contrast_detail(endpoints,"clock/"+key,"finish",level=level)
            lines.append([name,level.capitalize(),val(row,"a"),val(row,"b"),signed(row["difference"],2),
                          val(row,"se"),pct(f["a"]),pct(f["b"])])
    y=p.table(y+8,["Parent","Course","10 s","Full","Δ jumps","SE","Fin 10 s","Fin full"],lines,
              [78,66,54,49,72,48,74,74],left=(0,1),step=20,pt=10.2)
    y=p.note(y+6,"The first two numerical columns give jumps. Δ is bounded minus full. SE uses paired starts. Fin gives the finish rate. Fast and Gauge received another 5.24 million decisions per arm, Steady 4.19 million. One continuation seed per pair.")
    p.para(y+12,"A familiar clock reading might support repeated strides. It also hides the time left from the value network. Earlier falls change which states the learner sees late in practice. The comparisons cannot reveal which explanation is correct.",pt=11.,lead=14.6)
    p.end()



def study_order(p,seen,cues,endpoints,history,averages):
    y=p.begin("Comparison   /   Terrain","Does practice order matter?",
        "Heess and colleagues reported faster progress for one walker when the obstacles got taller along the track. Here every track offers seven height bands, in rising order or shuffled.")
    y=p.para(y,"Draw one height in each band. Keep the same seven values and placements at a given reset. The policy sees only the next hurdle. The course generator stays fixed throughout training. Two seeds per body share an earlier runner and the same number of additional PPO decisions per pair.")
    y=p.heading(y+14,"Which obstacles did the athletes actually see?")
    table=[]
    for task in ("cat","walk"):
        for order in ("rise","shuffle"):
            group=[r for r in seen if r["task"]==task and r["order"]==order]
            bands=sorted(set(int(r["low"]) for r in group))
            assert len(bands)==7 and len(group)==14
            fields=[]
            for band in bands:
                part=[r for r in group if int(r["low"])==band]
                fields.append(pct(mean(float(r["seen_fraction"]) for r in part)))
            table.append([BODY[task]+" / "+("Rising" if order=="rise" else "Shuffled"),*fields])
    y=p.table(y,["Height in cm","10–14","15–19","20–24","25–28","29–33","34–37","38–42"],
              table,[118]+[57]*7,pt=10.2,step=21.1)
    y=p.note(y+5,"Percentage of initiated training tracks on which the athlete received the indicated band for at least one decision. Average the two seeds equally. Training length is matched in actions. A runner may fall or run out of time, changing the number of resets and the amount of practice at each height.")
    y=p.heading(y+16,"What carried over to ordinary courses?")
    lines=[]
    for task in ("cat","walk"):
        for i in (0,1):
            tag=task+"rise"+str(i)
            ptag=task+"shuffle"+str(i)
            pick=lambda x:find(cues,task=task,label=x,gate=1,subset="all")
            h=contrast_detail(endpoints,"order/"+tag,"jumps")
            v=contrast_detail(endpoints,"order/"+tag,"jumps",level="varied")
            rows=pick(tag),pick(ptag)
            lines.append([BODY[task],str(h["seed"]),val(h,"a"),val(h,"b"),signed(h["difference"],2),
                          signed(v["difference"],2),*[signed(float(x["benefit"])*100,0) for x in rows]])
    y=p.table(y,["Body","Seed","High R","High S","Δ high","Δ varied","Cue R","Cue S"],lines,
               [60,68,62,62,62,76,58,57],step=21.4,pt=10.5)
    y=p.note(y+6,"Rising (R) and shuffled (S) last checkpoints on the same 100 starts. High gives jumps out of seven. Both differences are R minus S. Cue gives the effect in percentage points of a truthful 40 cm reading versus 12 cm at an identical first 40 cm hurdle. Separate seeds need not agree.")
    y=p.callout(y+12,"A related question in a different setting",
        "The earlier study varied the distribution of heights along the route. Our controls already know how to move and can jump before the extra practice. The body, reward, height information and landing tests also differ. The experiment compares two track layouts within this project.")
    p.link(M,y+19,"Heess et al. (2017)    /    Emergence of Locomotion Behaviours in Rich Environments, Fig. 6",
           "https://arxiv.org/pdf/1707.02286#page=7")
    p.end()
    y=p.begin("Comparison   /   Learning","Does one layout help sooner?",
        "Return to the same 24 additional starts after every saved update. Check both tasks on ordinary tracks. The policies receive no more updates during these races.")
    for i,(level,title) in enumerate((("high","High  /  30–42 cm"),("varied","Varied  /  10–42 cm"))):
        for j,(task,body) in enumerate(BODY.items()):
            y0=y+i*154
            x=M+j*267
            p.text(x,y0+11,body+"     ·     "+title,11.4,HEAVY,NAVY)
            subset=[r for r in history if r["task"]==task and r["level"]==level]
            steps=sorted(set(int(r["steps"]) for r in subset))
            yy=lambda v:y0+122-v*13.8
            xx=lambda v:x+21+v*209/steps[-1]
            for v in (0,2,4,6,7):
                p.line(x+21,yy(v),x+230,yy(v),QUIET)
                p.text(x+16,yy(v)+3,v,8.6,BOLD,GREY,1)
            for kind,col in (("rise",BLUE),("shuffle",RUST)):
                points=[]
                for step in steps:
                    subset2=[r for r in subset if int(r["steps"])==step and r["order"]==kind]
                    assert len(subset2)==2 and all(int(r["n"])==24 for r in subset2)
                    points.append((xx(step),yy(mean(float(r["jumps"]) for r in subset2))))
                for u,v in zip(points,points[1:]):
                    p.line(*u,*v,col,1.6,[4.,2.] if kind=="shuffle" else None)
                for u,v in points:
                    p.circle(u,v,2.1,col)
            for fraction in (0,.5,1.):
                v=fraction*steps[-1]
                p.text(xx(v),y0+137,f"{v/1.e6:.2f}",8.9,BOLD,GREY,.5)
    y+=310
    for j,(label,col) in enumerate((("Rising",BLUE),("Shuffled",RUST))):
        p.line(M+j*97,y,M+j*97+23,y,col,2.,[4.,2.] if j else None)
        p.text(M+j*97+30,y+3,label,10.,HEAVY,col)
    p.text(W-M,y+3,"Jumps of 7   /   millions of further decisions",10.,BOLD,INK,1)
    y=p.heading(y+21,"Mean performance throughout practice")
    body=[]
    for task in ("cat","walk"):
        for level in ("high","varied"):
            vals=[]
            for key in ("rise","shuffle"):
                group=[r for r in averages if r["task"]==task and r["level"]==level and r["order"]==key]
                vals.append(mean(float(r["average"]) for r in group))
            body.append([BODY[task],level.capitalize(),*[f"{a:.2f}" for a in vals],signed(vals[0]-vals[1],2)])
    y=p.table(y,["Body","Course","Rising","Shuffled","Δ jumps"],body,[90,115,102,107,101],
               left=(0,1),pt=10.5,step=20.8)
    y=p.note(y+6,"Average each pair of adjacent checkpoints, then take the mean of those intervals. The first and last points have half weight. All checkpoints are equally spaced for a given athlete. A larger number can mean an earlier improvement, a smaller regression or a higher plateau.")
    p.para(y+13,"Each curve averages two continuation seeds. Starts 92601–92624 are separate from the two training streams and the main comparisons. Every checkpoint uses the same starts, so points are related. The first point is the shared parent before any optimizer steps in this run.",pt=10.8,lead=14.4)
    p.end()



def motor_story(p,data):
    y=p.begin("Inside the policy","What changed before contact?",
        "Put the biped in exactly the same pose and change only the height reading. A physical collision cannot explain any difference at this instant.")
    rows=[r for r in data if r["name"]=="place-biped-81001-100"]
    assert len(rows)==198 and len({r["prefix"] for r in rows})==1
    t=float(rows[0]["reveal_s"])
    d=float(rows[0]["distance"])
    assert all(r["source"]=="flight/focus/512" for r in rows)
    bottom=p.image(y,FILM/"half-metre-0216.jpg",w=259)
    x=M+275
    v=p.para(y+3,f"<b>Inspect the upper lane.</b><br/>On start 81001 the biped reads the obstacle for the first time at {t:.3f} seconds. "
         f"The bar is at 10 m. Its distance from the torso is now {d:.3f} m.",x,CW-275,11.3,15.4)
    p.para(v+11,"Hold this state still. Query the same network with readings of 12 and 40 cm. The lower lane in the picture illustrates a separate placement test.",x,CW-275,10.8,14.9,GREY)
    y=p.heading(bottom+18,"One policy decision at the upper hurdle")
    joints=list(dict.fromkeys(r["joint"] for r in rows))
    lines=[]
    gap=[]
    raw=[]
    names=["Right hip","Right knee","Right ankle","Left hip","Left knee","Left ankle"]
    for k,j in enumerate(joints):
        l,h=[find(rows,reading=a,joint=j) for a in (12,40)]
        delta=float(h["command"])-float(l["command"])
        gap.append(delta)
        raw.append(float(h["mean"])-float(l["mean"]))
        lines.append([names[k],val(l,"std",3),val(l,"mean",3),val(h,"mean",3),val(l,"command",3),val(h,"command",3),signed(delta,3)])
    y=p.table(y,["Joint","σ","Mean 12","Mean 40","Sent 12","Sent 40","Δ sent"],lines,
              [96,52,77,77,69,69,75],pt=10.4,step=20.6)
    y=p.note(y+5,"These motor commands are normalized to the interval [−1, 1]. Means can be outside it. Joint order follows Walker2d. Each decision lasts 8 ms. All six values are recalculated from the first shared state and the saved weights for flight/focus/512.")
    k=max(range(len(gap)),key=lambda i:abs(gap[i]))
    lost=sum(abs(m)>.001 and abs(a)<=.001 for m,a in zip(raw,gap))
    y=p.callout(y+13,"What clipping hides",
        f"The biggest change was at the {names[k].lower()} ({signed(gap[k],3)}). At {lost} joints, two different means produced almost identical motor commands after clipping, within 0.001. This first action establishes a response to the input. It cannot explain the entire jump by itself.")
    y=p.heading(y+14,"Try exploitation and exploration on this pose")
    p.para(y,"Open <b>Inside the policy</b> below the height slider. The replay uses clipped means. Draw an example to add the saved spread σ times a standard Gaussian sample before clipping. Both readings share the same draw so that only the means differ. The calculation leaves the recorded motion unchanged.",pt=11.,lead=14.7)
    p.end()


def work_page(p,events,diffs,work,n):
    y=p.begin("Height response   /   A stronger alternative","Why not always aim high?",
        f"Give the same four entrants a constant height reading on all seven approaches. Each run still has real solid barriers, range and feedback from the moving body. Compare {n} matched courses per row.")
    data=[]
    roles=[(task,role,BODY[task]+"  /  "+ROLE[role]) for task in ("cat","walk") for role in ("race","teach")]
    for task,role,label in roles:
        for level in ("varied","high"):
            r=find(diffs,task=task,event=level,runner=role,control=role+"Tall",metric="jumps")
            cols=[val(find(events,task=task,level=level,label=role+s),"jumps") for s in ("","LowCue","Fixed","Tall")]
            data.append([label,"Mixed" if level=="varied" else "High",*cols,signed(r["difference"],2),val(r,"se")])
    y=p.table(y+6,["Policy","Bars","True","12","26","40","True − 40","SE"],data,
              [128,61,52,47,47,47,81,52],pt=10,step=19.5,left=(0,1))
    y=p.note(y+6,"Mean verified jumps out of seven. Mixed spans 10–42 cm. High spans 30–42 cm. A fixed number changes what the athlete senses. It cannot force the same jump. SE is the paired standard error over starts.")
    y=p.heading(y+14,"What does the low jump cost?")
    y=p.para(y,"Put a real 12 cm bar first. Report either 12 or 40 cm. From the first reading, total the positive work of all six motors over 2.4 seconds, stopping both at the earlier fall. Count every start. The last two columns show changes for the true reading relative to 40 cm.")
    data=[]
    for task,role,label in roles:
        r=find(work,task=task,role=role,subset="all")
        assert int(r["n"])==n
        data.append([label,r["short"],val(r,"low_positive",0),val(r,"over_positive",0),
                     signed(r["diff_positive"],0)+" ± "+val(r,"positive_se",0),signed(r["diff_metres"],2)])
    y=p.table(y+6,["Policy","Short","True J","Tall J","Δ J ± SE","Δ metres"],data,[130,60,70,71,102,82],step=20,pt=10.2)
    y=p.note(y+5,"J means joules. Multiply each fixed motor torque by the change of its joint angle in each physics step. Count positive contributions before adding across joints. Short counts pairs cut off early.")
    y=p.heading(y+14,"The same time can buy a different distance")
    data=[]
    for task,role,label in roles:
        r=find(work,task=task,role=role,subset="all")
        cells=[signed(r["diff_to_mark"],0),signed(r["diff_time_to_mark"],3),val(r,"max_past_mark",3)] if int(r["both_at_mark"]) else ["–"]*3
        data.append([label,r["both_at_mark"],*cells])
    y=p.table(y,["Policy","Pairs","Δ J","Δ seconds","Overshoot m"],data,[153,65,80,104,113],pt=10.3,step=19)
    y=p.note(y+5,"Keep pairs that verified both jumps and reached one metre beyond the bar in time. End each at its first such tick. Overshoot is the maximum extra distance across those runs. This group selects for success. Less work can reflect lost speed. The simulation does not model battery drain or metabolic efficiency.")
    p.end()



def margin_page(p,stats,cues,endpoints,n):
    y=p.begin("Training experiments   /   Height","How small should a small jump be?",
        "A biped made all 72 first jumps at three real heights on 24 development starts. It also made all 24 tall jumps with a false low reading. Its average marker response was slightly negative. What if the reward gives it a reason to lower the jump?")
    y=p.heading(y+3,"Keep the tall response, learn the smaller ones")
    y=p.para(y,"Use that policy and the preceding checkpoint as parents A and B. Add continuous height products to the observations, keeping the original actor coefficients fixed. With a 40 cm reading the new inputs vanish. All other readings can affect the six Gaussian means. The critic and the log standard deviations can also change.")
    y=p.para(y+6,"Within each pair use the same seed and 3,407,872 additional PPO decisions. Change only the height allowance in the passage and peak-gap rewards. The tight version favours a gap about 12.5 cm above the obstacle. The wider version allows 28.6 cm. Neither sets the actual trajectory.")
    y=p.heading(y+16,"One high jump or three different jumps?")
    lines=[]
    for j in (0,1):
        for k,title in [("base","Parent"),("tight","Tight"),("room","Wider")]:
            name=k+str(j)
            a=find(stats,task="walk",label=name)
            v=find(cues,task="walk",label=name,gate=1,subset="all")
            assert int(a["n"])==n
            lines.append([("A" if not j else "B")+"   /   "+title,*[val(a,"marker"+str(height),1) for height in (12,26,40)],
                    a["all_jumps"],a["demonstration"],a["actual40"],a["under40"],signed(100*float(v["benefit"]),0)])
    y=p.table(y,["Biped","12","26","40","All 3","Both","True","False","Net pp"],lines,
              [98,51,51,51,53,50,51,51,59],step=22,pt=10.2)
    y=p.note(y+5,"The first three columns give mean marker gaps in cm. All 3 counts starts with three real jumps. Both also requires three marker crossings and a rise of at least 1 cm at each step. True and False count actual 40 cm jumps when told 40 or 12 cm. Net is their difference in percentage points.")
    y=p.heading(y+15,"Across the full seven-bar course")
    lines=[]
    for j in (0,1):
        for level in ("varied","high"):
            r=contrast_detail(endpoints,"allowance/room"+str(j),"jumps",level=level)
            lines.append([("A" if not j else "B")+"  /  "+("Mixed" if level=="varied" else "High"),
                          val(r,"a"),val(r,"b"),signed(r["difference"],2),val(r,"se")])
    y=p.table(y,["Pair and course","Wider","Tight","Δ jumps","SE"],lines,[150,98,86,96,85],step=20)
    p.note(y+7,f"Last checkpoints on {n} starts. A and B share earlier training. Their settings and ages differ. Comparisons within rows isolate the extra allowance in that particular continuation. The change from a parent also includes additional practice, a bounded clock and new rewards.")
    p.end()


def cadence_page(p,ev,ep):
    y=p.begin("Training experiments   /   Approach","How early should a runner prepare?",
        "A first-bar trick can fail on the next stride. On 24 ordinary high practice courses one biped faced 109 approaches. Jump success varied with the phase of its stride when it first saw the height.")
    y=p.heading(y,"A troublesome moment in the stride")
    inputs=read(R/"selection/feet4/feet.csv")
    points=[]
    for trial,label in (("clock/steady/128","Steady"),("horizon/fast/128","Fast"),
                       ("horizon/fast/256","Fast, later"),("clock/gauge/256","Gauge")):
        rows=[r for r in inputs if r["source"]==trial]
        bad=[r for r in rows if -1.5<=float(r["vz"])<-.5]
        def count(items):
            return str(sum(int(r["jump"]) for r in items))+" / "+str(len(items))
        peak=find(read(R/"selection/cadence/summary.csv"),source=trial) if trial!="clock/gauge/256" else None
        points.append([label,count(bad),count([r for r in rows if r not in bad]),
                       val(peak,"distance50") if peak else "–",val(peak,"period50",3) if peak else "–"])
    y=p.table(y,["Biped","Descending band","Other speeds","Spacing m","Period s"],points,
              [100,126,109,93,87],step=20.6)
    y=p.note(y+5,"Jumps / approaches when torso velocity was between −1.5 and −0.5 m/s at the first 3.6 m reading line, or outside that interval. Last two columns are medians between successive torso peaks in the run-up, measured for three of these policies. The same starts contribute several observations.")
    y=p.heading(y+14,"Six matched continuations from Fast")
    y=p.para(y,"Give the biped early range alone for zero, about one or about two intervals between peaks. Reveal height at 3.6 m in all cases. The same 144 new inputs hold zeros, or eight range weights times the current pose, velocity and a constant. All coefficients start at zero in that block.")
    y=p.para(y+6,"For each range train with or without a one-time cost for entering the height window near −1 m/s. At the first control boundary after crossing the line, subtract 1,200 times a Gaussian curve centred there with width 0.48 m/s, before reward scaling. Keep PPO settings and initial weights identical.")
    data=[]
    for tag,dist in [("off","3.6 m"),("near","6.4 m"),("long","9.2 m")]:
        for flag in ("","Cost"):
            name="cadence/"+tag+flag
            row=lambda lev:next(r for r in ev if r["source"]==name+"/1792" and r["level"]==lev)
            h,v=row("high"),row("varied")
            data.append([dist,"Yes" if flag else "No",val(h,"jumps"),pct(h["finish"]),val(v,"jumps"),pct(v["finish"])])
    y=p.table(y+9,["Range","Cost","High jumps","Finish","Mixed jumps","Finish"],data,
              [78,59,110,71,114,83],step=20.2)
    details=[]
    for flag in ("","Cost"):
        candidates=[r for r in ep if r["first"].startswith("cadence/long"+flag+"/") and
                    r["setting"]=="preview_extent" and r["metric"]=="jumps" and r["level"]=="high"]
        if len(candidates)!=1:
            raise ValueError("Missing range contrast")
        r=candidates[0]
        details.append(signed(r["difference"],2)+" ± "+val(r,"se"))
    y=p.note(y+6,"High-course change from 3.6 to 9.2 m, in jumps ± paired SE, was "+details[0]+" without the cost and "+details[1]+" with it. Each setting used one seed and 7,340,032 decisions. More warning also changes how precisely the eight weights represent distance.")
    p.end()


def timing_page(p,summary,ep):
    y=p.begin("Biped   /   Timing","What if the change comes early?",
        "A public two-second countdown can help a biped react. The race clock may also tell it when to expect trouble. Move the whole schedule two seconds earlier or later while keeping the durations and warnings intact.")
    y=p.heading(y,"Freeze the selected runners and move the event")
    data=[]
    for ev in list(WEATHER)[1:]:
        for role in ("event","shared"):
            r=find(summary,event=ev,label=role)
            assert int(r["n"])==48
            data.append([WEATHER[ev] if role=="event" else "   Shared",*[str(round(48*float(r[k+"_finish"]))) for k in ("early","usual","late")],
                signed(100*float(r["change_finish"])),val(dict(v=100*float(r["se_finish"])),"v",1),
                val(r,"shift_post2")])
    y=p.table(y,["Runner","3 s","5 s","7 s","Shift pp","SE pp","After m"],data,[135,54,54,54,78,62,78],
              step=20,emph=(0,2,4,6))
    y=p.note(y+6,"Counts of full finishes on 48 additional starts, by first switch time. Shift is the mean of the two outer conditions minus usual timing in percentage points. Each paired SE uses 48 differences. After reports mean metres in the first two seconds back on Earth at the two shifted times.")
    y=p.heading(y+14,"Can timing variation in practice help?")
    y=p.para(y,"Within each event continue the same parent twice for 2,883,584 PPO decisions per arm. In Exact, rehearse the usual time. In Move, draw an offset from −1.6 to +1.6 seconds at reset. In both, the total assigned time in each world is the same. Falls change the time actually experienced.")
    data=[]
    for ev in list(WEATHER)[1:]:
        a=find(summary,event=ev,label="move")
        b=find(summary,event=ev,label="exact")
        r=contrast_detail(ep,"timed/"+ev+"Move","finish",level="",event=ev)
        data.append([WEATHER[ev],pct(r["a"]),pct(r["b"]),pct(a["shift_finish"]),pct(b["shift_finish"]),
                     signed(100*float(a["over_exact_finish"])),val(dict(v=100*float(a["paired_se_finish"])),"v",1)])
    y=p.table(y+8,["Training pair","Move","Exact","Move ±2 s","Exact ±2 s","Δ pp","SE pp"],data,
              [120,57,60,79,80,60,59],step=21,pt=10)
    y=p.note(y+6,"Finish rates from the last checkpoints. First pair of columns uses 100 normal starts. Next pair averages over shifted schedules on the separate 48 starts above. Δ and SE compare Move with Exact there. The selected race runner can coincide with a training endpoint.")
    p.callout(y+13,"What a timing effect can mean",
              "A shift also changes the pose at the transition and how much time remains after restoration. These runs test robustness to that combined change. They cannot isolate the clock sensor or demonstrate online learning.")
    p.end()


def posture_page(p,table):
    y=p.begin("The height test   /   Posture","Which part of the robot goes up?",
        "A robot can lift its centre of mass or shorten the distance down to its lowest point. At each peak gap, use all moving links and their real masses. The gold dot marks that centre. The green dot marks the lowest point.")
    y=p.image(y,"figures/peak.png",x=M+36,w=CW-72)
    case=find(read(R/"checks/practice-poses/posture/pairs.csv"),task="walk",role="teach",
              key="91001",condition="marker")
    assert case["source"]=="flight/focus/512"
    y=p.note(y+5,f"Practice start 91001, flight/focus/512. The 40 cm reading raised the centre by {val(case,'centre',1)} cm at peak gap. Extra reach took back {abs(float(case['reach'])):.1f} cm, leaving {val(case,'gap',1)} cm more clearance. All three runs have a flat marker.")
    y=p.heading(y+13,"40 cm reading minus 12 cm reading, in centimetres")
    body=[]
    for cond in ("marker","two_jumps"):
        for t,name in (("cat","Cat"),("walk","Biped")):
            for tag,label in (("teach","height"),("race","race")):
                r=find(table,task=t,role=tag,condition=cond)
                a="Flat" if cond=="marker" else "Solid"
                values=[signed(r[k]) if r[k] else "–" for k in ("gap_cm","centre_cm","reach_cm","floor_cm","apex_cm")]
                body.append([a+"   /   "+name+" "+label,r["n"],values[0],
                             val(r,"se_gap_cm",1) if r["se_gap_cm"] else "–",*values[1:]])
    y=p.table(y,["Track and role","Pairs","Gap","SE","Centre","Reach","Floor","Apex"],body,
              [143,48,53,42,65,57,50,57],step=18.3,pt=9.75,header_size=9.1,emph=(0,2))
    y=p.note(y+6,"Gap = Centre + Reach + Floor, before rounding. Reach is positive for a shorter vertical reach at 40 cm. Floor accounts for clipping negative gaps to zero. SE describes paired differences across starts. Apex compares maximum centre heights anywhere in the same window.")
    y=p.para(y+8,"Flat uses every pair reaching both windows. Solid uses only pairs verifying both real jumps, which selects successes. Each peak can occur at a different moment. Pose and centre height are linked by the same motion. This accounting cannot separate their causes.",pt=10.55,lead=14.1)
    p.end()


def length_page(p,series,ep):
    y=p.begin("Training experiments   /   Budget","Does the biped just need more time?",
        "Continue training for another 16.78 million decisions per run. Keep the starting weights and first rollout identical within each pair. Compare two constant learning rates. Measure every saved policy, including any collapse.")
    y=p.heading(y,"Mean jumps out of seven, on the same 24 high courses")
    x=M
    for label,colour in [("0.000007",BLUE),("0.000028",RUST)]:
        p.line(x,y+7,x+19,y+7,colour,2.4)
        p.text(x+25,y+10,label,10.3,BOLD,colour)
        x+=98
    p.text(W-M,y+10,"Additional decisions, millions",9.6,BOLD,GREY,1)
    y+=35
    checkpoints=[]
    wins=0
    for k,title in enumerate(("Steady   /   1","Steady   /   2","Wider allowance")):
        a=sorted([r for r in series if r["pair"]==str(k)],key=lambda r:int(r["updates"]))
        assert [int(r["updates"]) for r in a]==list(range(0,4097,256))
        assert all(int(r["n"])==24 and int(r["decisions"])==int(r["updates"])*4096 for r in a)
        x=M+(CW+9)*k/3.+16
        w=(CW-86)/3.
        p.text(x+w/2,y-5,title,10.2,HEAVY,NAVY,.5)
        px=lambda r:x+float(r["updates"])/4096*w
        py=lambda q:y+118-15.4*float(q)
        for v in (0,2,4,6,7):
            p.line(x,py(v),x+w,py(v),QUIET,.75)
            p.text(x-5,py(v)+2.5,str(v),8.2,BOLD,GREY,1)
        for i in (0,4,8,12,16):
            p.text(px(a[i]),py(0)+12,f"{float(a[i]['decisions'])/1e6:.1f}",8.,BOLD,GREY,.5)
        for path,tone in (("slow",BLUE),("usual",RUST)):
            xy=[(px(r),py(r[path+"_jumps"])) for r in a]
            for u,v in zip(xy,xy[1:]):
                p.line(*u,*v,tone,1.5)
            for u in xy:
                p.circle(*u,1.45,tone)
            gain=float(a[-1][path+"_jumps"])-float(a[0][path+"_jumps"])
            wins+=gain>0.
            checkpoints.append([title,"Lower" if path=="slow" else "Usual",*[val(a[i],path+"_jumps") for i in (0,4,8,16)],
                                signed(gain,2),pct(a[-1][path+"_finish"]),pct(a[-1][path+"_all_jumps"])])
    y+=141
    y=p.table(y,["Parent","Rate","Start","4.2 M","8.4 M","End","Gain","Finish","All 7"],checkpoints,
               [109,54,48,52,52,47,50,54,49],step=18.6,pt=9.6,header_size=8.75,left=(0,1))
    y=p.note(y+5,"Gain compares the endpoint with its own parent. Finish and All 7 are endpoint rates on 24 starts. The first two pairs share a parent. The third parent and its objective differ. The full curves use 2,448 races.")
    y=p.heading(y+13,"At the last checkpoint, on the 100 comparison starts")
    body=[]
    lower=0
    for i,tag in enumerate(("Steady   /   1","Steady   /   2","Wider allowance")):
        src="length/slow"+str(i)
        hi,va=[contrast_detail(ep,src,"jumps",level=course) for course in ("high","varied")]
        assert hi["setting"]==va["setting"]=="lr"
        lower+=float(hi['difference'])>0.
        body.append([tag,val(hi,"a"),val(hi,"b"),signed(hi["difference"],2),val(hi,"se"),
                     val(va,"a"),val(va,"b"),signed(va["difference"],2)])
    y=p.table(y,["Pair","Hi L","Hi U","Δ high","SE","Mix L","Mix U","Δ mix"],body,
              [127,51,51,62,45,57,57,65],step=19.5,pt=10)
    y=p.note(y+6,"Mean verified jumps at lower (L) and usual (U) rates on high and varied courses. Differences are L minus U. The high-course SE is paired across starts. The smaller rate is a quarter of the usual one.")
    p.callout(y+11,"More practice and smaller updates are different questions",
              f"{wins} of the six continuations finished above their own starting jump count on the 24-course plot. On high courses in the separate comparison, the lower rate led in {lower} of three pairs. That is too few training seeds for a general prescription.")
    p.end()

def discount_page(p,byseed,tests):
    y=p.begin("Freestyle   /   Return","Can a bad swimmer win its own game?",
        "The orange swimmer learned to move the origin of its front link. It can bend away from that point. But a shortcut only explains poor swimming if it also pays. Rescore both recorded swims using exactly the same two formulas.")
    bottom=p.image(y,"figures/point.png",w=294)
    x=M+308
    r=p.para(y+2,"<b>One second in.</b> At start 81001, seed 11011 and γ = 0.99, orange moves its reference 0.84 m and its whole body 0.13 m. Blue moves its body 0.14 m.",x,CW-308,10.9,14.2)
    p.para(r+8,"The three links have equal mass. The white ring is half a metre behind the first hinge. The gold cross is the mean of the three link centres. The markers can move apart.",x,CW-308,10.65,14.1,limit=bottom+7)
    y=p.heading(bottom+10,"Train with two rewards and two discounts")
    y=p.para(y,"Use the same five seed pairs with γ = 1 for a finite race. Keep λ = 0.95, 128 decisions per lane and the basic observation. The arms differing only in γ share the first sampled trajectories. Returns and advantages change. Each cell below averages 100 new starts per seed, then five seeds.")
    def m(group,col):
        assert len(group)==5
        return mean(float(r[col]) for r in group)
    body=[]
    for disc in ("0.99","1.0"):
        for obj,title in (("root","Root"),("body","Body")):
            group=[a for a in byseed if a["training"]==disc and a["objective"]==obj and a["discount"]==disc]
            body.append([title+"   /   "+disc]+[f"{m(group,c):.3f}" for c in (
                        "body","root","score_body","score_root","during","terminal")])
    y=p.table(y+9,["Reward   /   γ","Body m","Root m","G body","G root","Early","End"],body,
              [110,68,66,71,72,64,64],pt=10,step=20.6,emph=(1,3))
    y=p.note(y+5,"G uses the training discount. Multiply the discounted return by the 0.04 s control interval. This gives weighted progress minus scaled effort. G root − G body equals Early + End on each tape. The offset at step k is root progress minus body progress since reset.")
    y=p.para(y+7,"<b>Early</b> is the weighted sum of offsets after steps 1–499, with weight (1 − γ) times γ raised to k − 1. <b>End</b> is the final offset times γ raised to 499. At γ = 1 only End remains. The two terms follow by collecting the coefficients of each position in a sum of displacements.",pt=10.6,lead=14.15)
    y=p.heading(y+13,"Which swimmer scored better on the root objective?")
    body=[]
    for disc in ("0.99","1.0"):
        r=find(tests,question="body_minus_root",fixed=disc,discount=disc,metric="score_root")
        body.append([disc,*[signed(r[f"seed{k}"],2) for k in range(11011,11016)],
                     signed(r["difference"],2),val(r,"sd")])
    y=p.table(y,["Training γ","Run 1","Run 2","Run 3","Run 4","Run 5","Mean","SD"],body,
              [95,59,59,59,59,59,67,58],step=20)
    y=p.note(y+6,"Body-trained minus root-trained, scored on root movement at the same γ. A positive difference favours the body-trained swimmer even under its rival’s reward. This comparison uses frozen mean actions. A training discount also changes credit assignment and the value problem.")
    p.end()

def spacing_page(p,counts,paired,ep):
    y=p.begin("Biped   /   Repeated jumps","How much room for the next stride?",
        "On practice tracks a runner made 10 of 10 jumps at a spacing of 9 m, but just 8 of 14 at 8 m. Heights and landings also varied. Can spacing itself change the second jump?")
    y=p.para(y,"Move bars two through seven together. Keep the same first jump approach and all seven heights. "
        "Test every spacing from 6 to 14 m on 24 further starts. Check the poses and motor commands through the first full pass. Count a failure before the second jump as zero.")
    y=p.heading(y+15,"Verified second jumps out of 24")
    jobs=[(k,t) for k in range(3) for t in ("parent","read","zero")]
    def band(x,y,n,den):
        v=n/den
        hi=(0,99,113)
        lo=(248,250,253)
        col="#"+"".join(f"{round(a+v*(b-a)):02x}" for a,b in zip(lo,hi))
        p.box(x+1,y,33,17.7,col)
        p.text(x+17.5,y+12.5,str(n),10,HEAVY,PAPER if v>.74 else "#031027",.5)
    x=M+124
    p.box(M,y,CW,21,NAVY)
    p.text(M+7,y+14,"Starting runner",9.4,BOLD,PAPER)
    for i in range(9):
        p.text(x+35*i+17.5,y+14,str(i+6)+" m",9.4,BOLD,PAPER,.5)
    p.text(M+CW-8,y+14,"All gaps",9.4,BOLD,PAPER,1)
    y+=23
    for k,t in jobs:
        title=("Steady","Cadence","Mixed")[k] if t=="parent" else ("    + spacing" if t=="read" else "    + control")
        a=find(counts,label=t+str(k))
        assert int(a["n"])==24
        p.text(M+6,y+12.5,title,10.3,HEAVY if t=="parent" else BOLD,INK if t=="parent" else BLUE)
        for i in range(9):
            band(x+35*i,y,int(a["jump2_"+str(i+6)]),24)
        p.text(M+CW-8,y+12.5,pct(a["jump2"]),10,BOLD,NAVY,1)
        y+=24 if t=="zero" else 19.5
    y=p.note(y+2,"Darker means more jumps. Each parent continues twice for 6,815,744 new decisions per arm. After passage the spacing arm can read the distance between barriers until the next height sensor activates. The control receives zeros in the same channels. Both learn with a stronger pace reward.")
    y=p.heading(y+15,"Does the extra measurement help?")
    d=[]
    for k in range(3):
        row=find(paired,label="read"+str(k),metric="jump2")
        normal=contrast_detail(ep,"spacing/read"+str(k),"jumps")
        mixed=contrast_detail(ep,"spacing/read"+str(k),"jumps",level="varied")
        d.append([("Steady","Cadence","Mixed")[k],signed(float(row["difference"])*100),
                  f'{float(row["se"])*100:.1f}',val(normal,"a"),val(normal,"b"),
                  signed(normal["difference"],2),signed(mixed["difference"],2)])
    y=p.table(y,["Parent","Δ pp","SE pp","High +","High 0","Δ high","Δ varied"],d,
              [110,54,59,66,67,72,80],pt=10.3,step=22)
    y=p.note(y+6,"Δ pp is the spacing advantage in percentage points on bar two. Average the nine spacings within each start before calculating the paired SE. High + and High 0 give mean jumps out of seven on the usual 100 high tracks at the two endpoints. The last two columns show their differences in jump count.")
    p.note(y+10,"The three parent policies have different training histories. This is one continuation pair for each. The first practice observation also conditioned on jumping the preceding bar and crossing the next one. Full details in design/SPACING.md.")
    p.end()


def photo_page(p,cues,summary):
    y=p.begin("Photo review   /   Development film","Which foot will touch the bar?",
        "Two biped policies see a 12 cm reading on a 40 cm box. Both start on 81001. Stop each when its torso first crosses the centre of the obstacle. Orange looks higher. Would you award it the point?")
    data=load(ROOT/"films/photo-review.json")["data"]
    a,b=data["recordings"][0]
    assert [r["source"] for r in (a,b)]==["budget/slope/128","order/walkshuffle1/384"]
    assert (a["hit"]-a["cross"])*2==86 and round(b["nearest_mm"],1)==16.2
    y=p.image(y,FILM/"photo-review-0323.jpg")
    y=p.note(y+5,"Both times are real. Slope (orange) reaches this point at 5.926 s and Shuffle (blue) at 4.550 s. They are different policies. The right lens shows physical capsule shapes. The dotted line is the top of the 40 cm box.")
    y=p.para(y+10,"Orange has 40.9 cm of space underneath, but its trailing foot hits in the step 86–88 ms later. Blue has just 28.2 cm underneath. Its lower foot is still behind the box and comes up in time. Its nearest surface gets within 16.2 mm. With the correct reading, both make a verified jump.")
    y=p.heading(y+12,"Check both policies on 100 new starts")
    lines=[]
    for r,label,who in ((a,"film","Slope"),(b,"mixedFilm","Shuffle")):
        z=find(cues,task="walk",gate=1,subset="all",label=label)
        t=find(summary,task="walk",label=label)
        assert z["source"]==t["source"]==r["source"]
        lines.append([who,signed(z["gap_cm"]),val(z,"gap_cm_se",1),t["actual40"],t["under40"],
                      z["benefit_positive"],z["benefit_negative"],t["demonstration"]])
    y=p.table(y,["Runner","Δ cm","SE","True","Told 12","Help","Hurt","Graded"],lines,
              [83,59,53,58,69,60,56,77],step=21.8,pt=10.4,emph=(1,))
    y=p.note(y+6,"Δ cm compares peak floor gaps at markers with readings of 40 and 12 cm, with paired SE. True and Told 12 use a 40 cm box. Help and Hurt count opposite outcomes on that box. Graded requires three marker crossings, two successive increases of at least 1 cm and three real jumps on 12, 26 and 40 cm obstacles.")
    edge=load(ROOT/"films/one-centimetre.json")["data"]["traces"]
    assert [e["sample"]["height_cm"] for e in edge]==[41,42,42]
    assert [e["sample"]["jump"] for e in edge]==[1,0,1]
    assert all(e["sample"]["fell"] for e in edge)
    p.note(y+8,"In One centimetre, Shuffle reads 12 cm. It clears 41 cm by 6.7 mm at the closest sampled pose. "
        "Raise the box to 42 cm and it hits. A correct reading rescues that jump. All three runs end in falls later. "
        "These selected examples illustrate timing. The practice-order test uses matched training runs.")
    p.end()

def late_page(p,stats):
    y=p.begin("The late call   /   Sensor test","Can a correction save the jump?",
        "The first hurdle is solid and 40 cm tall throughout. Change the sensor once. "
        "Can the same frozen controller still adjust its feet when it is already close to the bar?")
    sample=read(R/"checks/late_practice/starts.csv")
    m=lambda n:find(sample,key=81001,task="cat",threshold_cm=n,initial=12)
    assert int(m(120)["jump"]) and int(m(60)["hit"]) and int(m(60)["changes_motor"])
    end=p.image(y,"figures/late.png",w=304)
    x=M+317
    p.text(x,y+13,"The 150 ms difference",13.8,HEAVY,NAVY,w=CW-317)
    y=p.para(y+22,"On filmed start 81001 the blue cat first reads 12 cm. Its reading changes to 40 cm at 3.25 s. "
        "It clears the bar. Delay the change until 3.40 s and its motors still respond, but it hits at 3.59 s. "
        "The other copies read 12 and 40 cm throughout.",x,CW-317,10.7,14.2)
    y=p.note(max(y,end)+7,"This example uses flying/gauge/384. Set 1.2 m and then 0.6 m in practice-late.html. "
        "The first eligible control steps were actually 1.14 and 0.53 m from the centre. The full screen shows the nearest later 50 Hz frame.")
    y=p.heading(y+14,"Repeat with the height finalists")
    rows=[]
    for t in ("cat","walk"):
        for a in (12,40):
            def get(cm):
                return find(stats,task=t,initial=a,threshold_cm=cm)
            assert get(360)["jumps"]==find(stats,task=t,initial=52-a,threshold_cm=-1)["jumps"]
            rows.append([BODY[t]+"   "+str(a)+" → "+str(52-a),*[get(k)["jumps"] for k in (360,300,240,180,120,60,0,-1)]])
    y=p.table(y,["Switch at","3.6 m","3.0 m","2.4 m","1.8 m","1.2 m","0.6 m","0 m","Never"],
        rows,[121,49,49,49,49,49,49,43,57],step=21,pt=10.5,emph=(0,2))
    y=p.note(y+7,"Verified jumps on the same 24 further starts at each threshold. The first reading occurs within 3.6 m. "
        "A switch there gives the final reading throughout. Zero means the first decision at or beyond torso crossing. "
        "Never keeps the original reading. Failures to reach the cue still count.")
    y=p.heading(y+14,"Is a changed command enough?")
    lines=[]
    for task in ("cat","walk"):
        r=find(stats,task=task,initial=12,threshold_cm=60)
        lines.append([BODY[task],r["changed"],r["prior"],r["response"],r["gains"],r["lost"],r["ties"]])
    y=p.table(y,["0.6 m","Changed","Hit first","Acted","Saved","Lost","Tied"],lines,
              [87,80,74,73,70,60,71],step=20.5)
    p.note(y+6,"Change 12 to 40 cm. Count readings changed, hits by the switch and motor responses before either first contact. Compare jumps to keeping 12 cm. The paired table includes standard errors. Different postures and motor rates make a universal reaction deadline unlikely. No policy weights change during a race.")
    p.end()


def between_page(p,solid,screen,film):
    y=p.begin("Physics checks   /   Between ticks","Could a foot slip through a hurdle?",
        "Checking a few frames can miss a collision. Even the simulator works at discrete times. "
        "For the credited jumps we asked a narrower question about the geometry between successive poses.")
    y=p.heading(y,"Try to break the check")
    y=p.para(y,"Move an entire runner horizontally by 5 m in a single artificial test interval. At both endpoints every part clears the box. "
        "There is a box at 2.5 m and the lowest point is just 1 cm off the ground. The sweep detects a crossing for both bodies. "
        "Separate tests include a near miss and an exact touch. Unresolved cases keep that label.")
    y=p.heading(y+15,"Bound the motion of every rigid link")
    y=p.para(y,"Join successive samples with a straight line in joint coordinates. Two slides and seven angles change at constant rates. The resulting feet travel on curves. "
        "Measure distance d from each capsule axis to the bar rectangle and subtract its radius. "
        "Over one interval, rescaled to unit time, a bound on its rate of change is")
    y=p.callout(y+11,"L = length of slide change + sum of R × absolute angle change",
        "For each hinge, add the fixed link lengths back to that hinge from the farther capsule endpoint. "
        "This gives a radius bound R. A rotation moves an endpoint by at most the radius times the angle change in radians. "
        "All points along the axis obey the same bound. Minimizing distance over these points and the rectangle preserves it.")
    y=p.para(y+13,"At fractional time t the distance is at least d(0) − tL. It is also at least d(1) − (1 − t)L. "
        "Their mean gives the lower bound <b>(d(0) + d(1) − L) / 2</b> everywhere. "
        "If the bound leaves doubt, check the exact midpoint pose and split that interval in two.")
    y=p.heading(y+16,"Recheck the credited high-course jumps")
    grid=[]
    for task in ("cat","walk"):
        for tag in ("race","teach"):
            r=find(solid,task=task,label=tag)
            assert sum(int(r[k]) for k in ("separated","sweep_overlap","unresolved"))==int(r["jumps"])
            grid.append([BODY[task]+" / "+ROLE[tag],r["jumps"],r["extra_poses"],r["separated"],r["sweep_overlap"],r["unresolved"]])
    y=p.table(y,["Role","Jumps","Midpoints","Clear","Overlap","Unresolved"],grid,
            [119,66,87,66,80,97],step=22,pt=10.6,emph=(0,2))
    y=p.note(y+7,"Midpoints counts extra poses. Clear requires a strictly positive lower bound above 10⁻⁸ m at every link and interval. A negative sample below −10⁻⁸ m indicates overlap. The calculation stops at depth 16 or 8,192 new poses per jump.")
    def change(task,label):
        r=find(screen,task=task,label=label)
        assert int(r["n"])==100
        return r["all_seven"]+" → "+r["also_separated"]
    extra=sum(b["interpolation"]!="separated" for b in film)
    y=p.para(y+9,"<b>What if all seven also had to pass this check?</b> Perfect runs in 100 starts, "
        "from official to stricter count. Cat race "+change("cat","race")+", cat height "+change("cat","teach")+
        ", biped race "+change("walk","race")+", biped height "+change("walk","teach")+
        ". Across the two full hurdle films, "+str(extra)+" of "+str(len(film))+" credited jumps were flagged.",pt=10.8,lead=14.1)
    p.note(y+8,"This post hoc sensitivity check leaves the awards unchanged. A chosen interpolation of joint positions can differ from the path the physics would follow at a finer step. See design/BETWEEN.md and tools/clearance.py.")
    p.end()

def overview(p,events,cues,summary,seeds,n,screen,timing):
    y=p.begin("Results at a glance","Can one policy choose its jump?",
        "Give the same body the same run-up twice. Keep a real 40 cm hurdle in both lanes. "
        "In one run tell it the truth. In the other say 12 cm. We can now ask whether the information helps on identical terrain.")
    rows=[]
    for task in BODY:
        r=find(cues,task=task,gate=1,subset="all",label="teach")
        s=find(summary,task=task,label="teach")
        assert int(s["n"])==int(r["n"])==n
        rows.append([BODY[task],signed(r["gap_cm"]),s["demonstration"],s["actual40"],s["under40"],
                     r["benefit_positive"],r["benefit_negative"]])
    y=p.table(y,["Body","Lift cm","Graded","True","Told 12","Gained","Lost"],rows,
        [85,73,75,63,79,71,69],step=25,pt=11.)
    y=p.note(y+7,f"Gauge and Leap each face {n} fresh starts. Lift compares 40 and 12 cm readings on flat ground. Graded requires a rise of at least 1 cm at each step from 12 to 26 to 40 cm at a marker, plus verified jumps over all three solid heights. The last four columns use the same 40 cm box.")
    y=p.heading(y+14,"Repeated jumps raise the stakes")
    a,b=[find(events,task=t,level="high",label="race") for t in BODY]
    ca,bi=[find(screen,task=t,label="race")["also_separated"] for t in BODY]
    y=p.para(y,f"The race finalists Vault and Spring faced seven barriers 30–42 cm high in 20 seconds. They cleared all seven and "
             f"finished on <b>{round(float(a['all_jumps'])*n)} of {n}</b> starts for the cat and "
             f"<b>{round(float(b['all_jumps'])*n)} of {n}</b> for the biped. Requiring separation between physics steps too "
             f"gives {ca} and {bi} under the interpolation on page 41. A constant high reading was competitive on this course (page 13).")
    y=p.heading(y+15,"Can a biped run under changing physics?")
    rows=[]
    for event in ("moon","ice","leg","mix"):
        x=lambda name:find(events,task="physics",label=name,event=event)
        rows.append([WEATHER[event],*[pct(x(label)["finish"]) for label in ("Walker","common","special")],
                     pct(x("special")["goal"]),val(x("special"),"metres",1)])
    y=p.table(y,["World","Original","Shared","Specialist","Strict","Metres"],rows,
              [101,82,77,93,75,87],step=20.8,pt=10.5)
    y=p.note(y+6,"The middle three columns show 20 s finishes. Strict also requires 50 m and sustained changes in the loaded leading foot. Strict and metres refer to the specialist. Each event selects a separate specialist. The shared policy has one set of weights.")
    y=p.heading(y+13,"Can a swimmer win by turning?")
    s=find(seeds,task="pool",treatment="velocity",metric="metres")
    assert int(s["n_seeds"])==5
    y=p.para(y,f"Scoring travel by the centre of mass exposes a difference. With matched training, swimmers rewarded for body travel averaged <b>{val(s,'a')} m</b>. Those rewarded for the front reference point averaged <b>{val(s,'b')} m</b> of body travel. These means weight five training seeds equally.")
    moon=find(timing,event="moon",label="event")
    m=int(moon["n"])
    early,usual,late=[round(m*float(moon[col+"_finish"])) for col in ("early","usual","late")]
    p.callout(y+13,"What these results establish",
        f"These counts test selected weights across starts. Retraining could give different results. Timing matters. On {m} additional starts, the Moon specialist finished {usual} times on schedule, {early} with an early change and {late} with a late change (page 39). This development study is separate from the original championship.")
    p.end()


def guide(p):
    y=p.begin("Reader’s guide","Choose your route",
        "Open WATCH.html in the project or START_HERE.html in the full archive. The 90-second cut pairs two filmed approaches with further tests. "
        "For a quick read, try pages 2, 13, 15, 34, 36 and 43. For a technical defence, use the sections below.")
    groups=[
        ("The problem and PPO",4,6,"Observations, rewards, exploration and training budgets"),
        ("Judging a jump",7,10,"Physical contacts, landing and the photo review"),
        ("How learning changes the motors",11,12,"First reading and practice curves"),
        ("The main comparison",13,15,"Seven hurdles, streaks and an identical real obstacle"),
        ("Height, work and timing",16,19,"Centre motion, posture, energy and crossing alignment"),
        ("Test the sensor",20,23,"One-centimetre sweep, late calls, later jumps and run-ups"),
        ("Training choices",24,30,"Clock, cadence, approach, order and matched controls"),
        ("Better PPO or just more PPO?",31,33,"Advantage horizon, practice length and action noise"),
        ("Swimming",34,35,"Two reward definitions and two discounts"),
        ("Bipeds in changing conditions",36,39,"Four events, public warning, balance and timing"),
        ("Numerical checks",40,41,"Ground contact, integration steps and interval bounds"),
        ("Interpretation and reproduction",42,44,"Related work, limitations, source code and evidence")]
    for i,(name,start,end,description) in enumerate(groups):
        y0=y+37.2*i
        p.box(M,y0,CW,35,PALE if i%2==0 else "#F5F8FB")
        p.text(M+10,y0+22,f"{start:02d}–{end:02d}",11,HEAVY,BLUE)
        p.text(M+72,y0+14,name,11.3,HEAVY,NAVY)
        p.text(M+72,y0+27,description,9.8,MAIN,GREY)
        p.text(W-M-14,y0+23,"↗",13.4,BOLD,BLUE,1)
        p.c.linkRect("",str(start),(M,H-y0-35,W-M,H-y0),relative=0,thickness=0)
    y=p.heading(y+37.2*len(groups)+16,"A question for the room")
    y=p.para(y,"Two runners read 12 cm on a 40 cm hurdle. At the instant each torso crosses, one body is 40.9 cm off the floor and the other just 28.2 cm. Who hits the hurdle? Pause the foot camera at zero in <b>films/photo-review.mp4</b> and let the room vote.")
    p.note(y+11,"Use height.html to set a height, challenge.html to vote on three jumps and late.html to change the reading during an approach. The viewer replays recorded poses. The Live application runs new physics. Full controls are in live/README.md.")
    p.end()

def context_page(p):
    y=p.begin("Related work and course scope","What can we compare fairly?",
        "We used public examples to ask sharper questions. The learning rule comes from the course. "
        "A score in metres, jumps or returns only makes sense with its own simulator, observation and stopping rule.")
    y=p.heading(y,"1    Does the order of obstacles matter?")
    y=p.para(y,"Heess and colleagues reported faster improvement for a planar walker on layouts that became more difficult along the route. "
        "We compared rising and shuffled tracks with the same seven generated heights for a given course. A biped can fall early, so equal assignments need not give equal experience. "
        "Pages 28–29 compare both practice order and speed of learning from already trained parents.")
    p.link(M,y+14,"Heess et al. (2017)   /   Emergence of Locomotion Behaviours in Rich Environments, Fig. 6",
           "https://arxiv.org/pdf/1707.02286#page=7")
    y=p.heading(y+35,"2    Does adaptive jumping require a separate controller?")
    y=p.para(y,"CAJun trained a high-level policy over a separate leg controller and demonstrated successive jumps over gaps with a quadruped. "
        "Here a single network per finalist outputs continuous motor commands. We ask whether a reported vertical height changes movement before impact. "
        "The gap widths in that work cannot serve as our vertical clearance benchmark.")
    p.link(M,y+14,"Yang et al. (2023)   /   CAJun, Conference on Robot Learning",
           "https://proceedings.mlr.press/v229/yang23b.html")
    y=p.heading(y+35,"3    Why question the swimmer’s reward?")
    y=p.para(y,"Gymnasium’s Swimmer uses displacement of a front reference point per unit time and a squared-action cost. "
        "Its implementation reads the first two generalized positions. We keep a root-speed comparison and additionally reward the motion of the entire mass. "
        "Our 500-action swim, explicit clock and lateral trials use their own rules. Our biped uses the legacy Walker2d model, distinct from the v5 XML.")
    x=p.link(M,y+14,"Swimmer task","https://gymnasium.farama.org/environments/mujoco/swimmer/")
    x=p.link(x+16,y+14,"Swimmer v1.3.0 source","https://github.com/Farama-Foundation/Gymnasium/blob/v1.3.0/gymnasium/envs/mujoco/swimmer_v5.py#L202-L210")
    p.link(x+16,y+14,"Walker2d versions","https://gymnasium.farama.org/environments/mujoco/walker2d/")
    y=p.heading(y+37,"Which parts are reinforcement learning?")
    y=p.para(y,"Finite horizons, states and observations, reward design, stochastic exploration, actor–critic learning, Gaussian actions, clipped PPO and GAE are the course methods here. "
        "The observations, rigid-body models, course generator, initial states, replay verification and paired arithmetic are design and engineering choices. "
        "No external controller, trajectory optimizer or expert motion targets supply training actions.")
    x=p.link(M,y+15,"Haifa 2026","https://teddylazebnik.com/academia/courses/haifa-rl-2026.html")
    x=p.link(x+16,y+15,"Haifa 2027","https://teddylazebnik.com/academia/courses/haifa-rl-2027.html")
    x=p.link(x+16,y+15,"Haifa summary, pp. 9–11","https://teddylazebnik.com/files/haifa_rl_course/course_summary.pdf#page=9")
    p.link(x+16,y+15,"ACML Lecture 10, pp. 35–36",
           "https://acml.teddylazebnik.com/rl-course/slides/ACML_RL_Lecture10_Policy_Gradients_and_Actor-Critics.pdf#page=35")
    p.note(y+29,"The course audit used the supplied copy of the Haifa summary and the live ACML slides. The Haifa site could not be retrieved during this extension. See METHODS.md for the checked copy and hash.")
    p.end()


def reproduction_page(p,doc,digest):
    y=p.begin("Reproducibility","From a result to its recording",
        "The archive keeps the actor weights, batch settings and individual trials. Use the Research edition to verify the measurements. "
        "The Classroom edition includes the films, offline experiments and exported Live roster.")
    y=p.table(y,["Question","Start here in the Research folder"],[
        ["Which exact athletes?","design/choices.json and design/lock.json"],
        ["Which other candidates?","results/selection/shortlist/rank.csv"],
        ["How much practice?","results/ledger/cost.csv and comparison/ancestry.csv¹"],
        ["What did PPO actually use?","results/BATCH/RUN/config.json and progress.csv"],
        ["Did the obstacle touch a foot?","results/comparison/walk/bars.csv and checks/ground¹"],
        ["What if we change the sensor?","results/comparison/cue1/branches.csv"],
        ["What about all training pairs?","results/analysis/endpoints.csv"],
        ["Which data are shown on screen?","films/NAME.json and results/checks/media"]
    ],[185,330],pt=10.1,step=22,left=(0,1))
    y=p.note(y+6,"¹ Both paths are relative to results/. Replace capitalized components with the batch, trial or film name. For the third and fifth hurdle, use cue3 and cue5. Every recorded outcome has a start identifier.")
    y=p.heading(y+15,"Verify first, then reproduce")
    y=p.para(y,"From the extracted extras directory, run <b>./run compare.py check</b> and <b>./run compare.py audit</b>. "
        "The first rebuilds the protocol description from the current code and weights. The second checks records against that plan. "
        "The full comparison used "+f"<b>{doc['course_runs']:,}</b> course runs and <b>{doc['branch_runs']:,}</b> additional branches. "
        "These totals count all labels, including any exact repeats. The 100 shared starts remain the units of the main within-policy tests.")
    y=p.note(y+7,"SHA-256 of design/lock.json")
    p.text(M,y+13,digest,10.,BOLD,BLUE,w=CW)
    y=p.heading(y+36,"Rebuild without disturbing the original")
    y=p.para(y,"REPRODUCE.md lists dependencies, lightweight checks, new output locations and a way to reconstruct training in a separate directory. "
        "Record the software versions. The same initial policy, seed and first batch provide strong checks. A different arithmetic order can still change a later collision and snowball into a different race.")
    y=p.callout(y+14,"Credits and scope",
        "This team-neutral supplement used substantial ChatGPT and Codex assistance in design, development, analysis, writing, visuals and testing. "
        "The trajectories are simulations. CREDITS.md records model, artwork, software and font sources. The authors should add their actual contributions and review every claim before submission.")
    p.end()



def interpretation(p):
    y=p.begin("Interpretation","When the wrong reading wins",
        "Take one biped from practice. Duplicate it at the line and change only its height input. "
        "Would a race with seven very tall hurdles always favour the runner that sees their true heights?")
    data=load(ROOT/"films/reversal.json")["data"]
    assert data["selected"] and data["cohort"]=="practice"
    b=data["benchmark"]
    a,c=b["scores"]["actual"],b["scores"]["low"]
    assert len(a)==len(c)==b["n"]==24
    right=M+289
    bottom=p.image(y,FILM/"reversal-0839.jpg",w=275)
    p.text(right,y+17,"Truth or twelve?",14,HEAVY,BLUE)
    p.para(y+29,"On start 92001, the orange copy sees 12 cm on every obstacle. "
        "It hits the second one and falls. Blue clears all seven. On 92002, orange hits hurdle four, recovers and beats blue.",
        right,CW-289,11.1,15.4,INK)
    y=p.table(bottom+12,["Practice starts","True reading","Fixed 12 cm","Difference"],[
        ["92001",a[0],c[0],signed(a[0]-c[0],0)],
        ["92002",a[1],c[1],signed(a[1]-c[1],0)],
        ["Mean of all 24",f"{mean(a):.2f}",f"{mean(c):.2f}",signed(b["delta"],3)]
    ],[178,110,114,113],pt=10.9,step=22,emph=(2,))
    y=p.note(y+7,f"Verified jumps on 30–42 cm obstacles. Blue did better on {b['up']} courses, worse on {b['down']} and tied on {b['same']}. "
        "We selected these two races for the contrast. They are included in the mean. The checkpoint is cadence/nearCost/1152.")
    y=p.heading(y+14,"How far does the evidence travel?")
    y=p.para(y,"<b>From a reading to a jump.</b> Changing only the reported height can establish a response to that input. "
        "Once commands diverge, the body can reach each later bar in a different pose. A seven-bar result combines all those changes. "
        "Even a perfect first jump says little about the next take-off.")
    y=p.para(y+9,"<b>From one policy to a recipe.</b> Exploring many settings and choosing checkpoints favours fortunate runs. "
        "Fresh starts estimate performance for those frozen weights. A hundred starts do not provide a hundred independent training seeds. "
        "The smaller, budget-matched comparisons tell us more about changing a training choice.")
    y=p.para(y+9,"<b>From simulation to sport.</b> Two-dimensional bodies, exact sensors, simplified fluid drag and fixed rigid obstacles "
        "limit the analogy with people and animals. A physical impact can change the next motion even if the contact looks tiny at film speed.")
    y=p.callout(y+14,"What would change our confidence?",
        "Freeze two promising recipes before practice. Train them from several independent parent policies, vary sensor noise and include unseen spacing patterns. Keep the same landing rule and count every failed approach.")
    p.end()


def build(destination):
    if destination.exists():
        raise FileExistsError(destination)
    lock=ROOT/"design/lock.json"
    doc=load(lock)
    digest=hashlib.sha256(lock.read_bytes()).hexdigest()
    assert doc["keys"]==list(range(94001,94101))
    assert all(hashlib.sha256((ROOT/file).read_bytes()).hexdigest()==value for file,value in doc["code"].items())
    n=len(doc["keys"])
    base=R/"comparison"
    s=lambda field:read(A/(field+".csv"))
    chk=lambda field:read(R/"checks"/(field+".csv"))
    ev=s("events")
    ledger=read(R/"ledger"/"cost.csv")
    cues=s("cues")
    response=s("response_summary")
    ep=s("endpoints")
    summary=s("seed_means")
    paired=s("paired")
    pairs=s("training_pairs")
    geom=chk("ground/geometry")
    p=Page(destination)
    summary_card(p,ev,n)
    overview(p,ev,cues,response,summary,n,chk("clearance/sensitivity"),chk("timing/summary"))
    guide(p)
    intro(p)
    formulation(p,ev)
    decisions_page(p,ledger,ev)
    judge(p)
    landings(p)
    slider(p)
    photo_page(p,cues,response)
    motor_story(p,chk("first_command/commands"))
    practice_curves(p,read(R/"learning"/"summary.csv"))
    hurdle_page(p,ev,paired,base,n)
    sequence_page(p,s("sequence"),n)
    readout(p,cues,response,n)
    posture_page(p,chk("posture/summary"))
    work_page(p,ev,paired,chk("work/summary"),n)
    examples(p,cues,response)
    alignment_page(p,s("alignment_summary"),cues,n)
    fine(p,read(R/"height_grid"/"summary.csv"))
    late_page(p,chk("late/summary"))
    other_heights(p,cues,response,ev,n)
    positions(p,chk("distance/table"))
    time_page(p,read(R/"selection/clock/summary.csv"),ep)
    cadence_page(p,ev,ep)
    spacing_page(p,chk("spacing/counts"),chk("spacing/differences"),ep)
    margin_page(p,response,cues,ep,n)
    study_order(p,s("assigned_and_seen"),cues,ep,chk("order_progress/curve"),chk("order_progress/average"))
    matched_cat(p,pairs,summary,cues)
    optimisation(p,ep,ledger)
    length_page(p,chk("length/curve"),ep)
    noise_page(p,chk("spread/initial"),ep)
    swim_page(p,ev,summary,pairs)
    discount_page(p,chk("discount/seeds"),chk("discount/pairs"))
    worlds_page(p,ev,paired,n)
    signals(p,ev,ep,FILM/"race-mix-0907.jpg")
    mechanics(p,ep,ev)
    timing_page(p,chk("timing/summary"),ep)
    resolution(p,geom,chk("sensitivity/sensitivity"))
    between_page(p,geom,chk("clearance/sensitivity"),chk("clearance/films"))
    context_page(p)
    interpretation(p)
    reproduction_page(p,doc,digest)
    assert p.index==44
    p.finish()
    print(destination,p.index,"pages",digest)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=DEST)
    build(parser.parse_args().out)

