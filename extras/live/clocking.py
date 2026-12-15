"""A high peak can be too late. Compare the real first contact and a flat runway."""
import argparse
import csv
import json
import hashlib
import numpy as np
import cv2 as cv
from practice import ROOT,OUT,sha
from measure import spec
from geometry import axes,distance
from movies_extra import encode,FPS
from lens_extra import (MINT,RED,COLD,CHARCOAL,AA,athlete,chip,colors,gold,navy,white,
                        marque,ink,slash,point,turf,draw_bar,typefit as txt,black,mix)

KEY=91012
BODY="walk"
FLAT=("mark12","mark40")
REAL=("under","high")
NAMES=FLAT+REAL
S=319
Y=818
PANEL=960
PERIOD=.002
BREAKS=("open","cross","top","box","contact","pass","end")


def scene_list(rows):
    """One clock for both views, with explicit holds at two individual instants."""
    crossings=tuple(int(rows[k]["cross"]) for k in FLAT)
    peaks=tuple(int(rows[k]["peak_at"]) for k in FLAT)
    impact=int(rows["under"]["impact"])
    first=impact-149
    mid=int(rows["high"]["cross"])
    end=int(rows["high"]["landed"])+round(.2/PERIOD)+1
    assert 0<first<impact<min(crossings)<=max(crossings)==mid<min(peaks)
    assert int(rows["high"]["jump"]) and not int(rows["under"]["jump"])
    assert int(rows["high"]["stable"]) and int(rows["under"]["impact"])>=0
    commands=[]
    def hold(phase,pair,count):
        commands.extend([[phase,*pair] for k in range(count)])
    def play(phase,t,u,slow=8,start=None,stop=None):
        ticks=1/(FPS*slow*PERIOD)
        for frame in range(round((u-t)/ticks)):
            step=t+round(frame*ticks)
            # Hold the first copy that reaches the indicated pose. Release
            # each exactly where it stopped, without reversing either clock.
            def sample(k):
                tick=max(step,start[k]) if start else step
                return min(tick,stop[k]) if stop else tick
            commands.append([phase,sample(0),sample(1)])
    hold("open",[first]*2,98)
    play("approach",first,max(crossings),stop=crossings)
    hold("cross",crossings,159)
    play("rise",min(crossings),max(peaks),start=crossings,stop=peaks)
    hold("top",peaks,154)
    hold("box",[first]*2,96)
    play("solid",first,impact)
    hold("contact",[impact]*2,108)
    play("over",impact,mid)
    hold("pass",[mid]*2,138)
    play("land",mid,end,4)
    hold("end",[end]*2,166)
    return commands


def load():
    d=OUT/"examples"/"timing-case"
    with (d/"branches.csv").open() as f:
        rows={r["branch"]:r for r in csv.DictReader(f) if int(r["key"])==KEY and r["branch"] in NAMES}
    plan=json.loads((d/"plan.json").read_text())
    assert len(rows)==4 and plan["complete"] and len({r["pre"] for r in rows.values()})==1
    assert len({r["source"] for r in rows.values()})==1
    source=rows["high"]["source"]
    assert source=="reserve/again/384"
    assert sha(spec(BODY,source)[0])==plan["weights"][source]
    out=dict(task=BODY,key=KEY,source=source,hash=plan["weights"][source],selected=True,
             dt=PERIOD,ticks=scene_list(rows),records=rows)
    stop=max(max(l,r) for _,l,r in out["ticks"])
    q,gap,parts={},{},{}
    for name in NAMES:
        r=rows[name]
        with np.load(d/f"{BODY}-{KEY}-{name}.npz") as z:
            full,v=z["q"],z["v"]
            assert float(z["dt"])==PERIOD and len(full)>stop
            assert hashlib.sha256(full.tobytes()+v.tobytes()).hexdigest()==r["digest"]
            q[name]=full[:stop+1]
            gap[name]=z["gap"][:stop+1].clip(0.)
            p,rad,links,dt=axes(BODY,q[name])
            assert dt==PERIOD
            parts[name]=p
            floor=(p[...,1].min(axis=-1)-rad).min(axis=-1)
            np.testing.assert_allclose(floor,z["gap"][:stop+1],atol=1.e-10,rtol=0)
        if name in FLAT:
            assert r["jump"]=="" and r["collision"]=="0"
            assert float(r["peak_gap"])==gap[name][int(r["peak_at"])]
        else:
            assert r["collision"]=="1" and int(r["height_cm"])==40
    # Both bodies physically match their corresponding marker branch right
    # up to impact. The successful branch has no deflection from a collision.
    t=int(rows["under"]["impact"])
    np.testing.assert_array_equal(q["mark12"][:t],q["under"][:t])
    np.testing.assert_array_equal(q["mark40"],q["high"])
    pos=float(rows["high"]["bar"])
    assert all(float(r["bar"])==pos for r in rows.values())
    d=distance(parts["high"],rad,pos,.4)
    i,k=np.unravel_index(d.argmin(),d.shape)
    assert d.min()>0.
    out["closest"]=dict(tick=int(i),part=links[k],metres=float(d[i,k]))
    return out,q,gap,parts,rad


class Timing:
    def __init__(self):
        self.rec,self.q,self.gap,self.parts,self.rad=load()
        self.plan=self.rec["ticks"]
        self.rows=self.rec["records"]
        self.at=float(self.rows["high"]["bar"])
        self.cache={}
        self.index={tag:next(i for i,row in enumerate(self.plan) if row[0]==tag) for tag in BREAKS}

    def feet(self,im,key,j,x0,c):
        """Render the actual shins and feet over the team livery at true diameters."""
        p=self.parts[key][j]*[S,-S]+[x0,Y]
        x=x0+S*(self.q[key][j,0]-self.q[key][0,0])
        cv.ellipse(im,(round(x),Y+3),(150,8),0,0,360,CHARCOAL,-1,AA)
        for k in (4,5,6,1,2,3,0):
            a,b=p[k]
            width=max(2,round(self.rad[k]*2*S))
            coat=c if k<=3 else mix(c,CHARCOAL,.42)
            cv.line(im,point(a),point(b),CHARCOAL,width+4,AA)
            cv.line(im,point(a),point(b),coat,width,AA)
            if k:
                cv.circle(im,point(a),round(width*.35),white,-1,AA)
            if k in (3,6):
                cv.line(im,point(a),point(b),CHARCOAL,6,AA)
        # The visor identifies the athlete. It is decorative.
        end=p[0,1]
        axis=(end-p[0,0])/np.linalg.norm(end-p[0,0])
        across=np.array([-axis[1],axis[0]])
        head=end+axis*.083*S
        cv.circle(im,point(head),47,CHARCOAL,-1,AA)
        cv.circle(im,point(head),43,c,-1,AA)
        cv.line(im,point(head-16*across),point(head+34*across),CHARCOAL,30,AA)
        cv.circle(im,point(head+25*across),7,gold,-1,AA)

    def frame(self,i):
        phase,a,b=self.plan[i]
        if phase in self.cache:
            return self.cache[phase]
        solid=i>=self.index["box"]
        names=REAL if solid else FLAT
        when=(a,b)
        centre=np.mean([self.q[k][j,0]-self.q[k][0,0] for k,j in zip(names,when)])
        # Track both at the same speed, preserving forward separation.
        base=PANEL/2-S*(.85*centre+.15*self.at)
        at=round(base+S*self.at)
        left=turf(0,at,S,Y)
        im=left.copy()
        im[:,PANEL:]=left[:,:PANEL]
        for n,(key,j) in enumerate(zip(names,when)):
            # Draw inside a lane-local copy to avoid any overlap at the divider.
            pane=im[:,PANEL*n:PANEL*(n+1)].copy()
            c=colors[n]
            if not solid:
                for v in range(Y-288,Y,24):
                    cv.line(pane,(at,v),(at,v+13),navy,8,AA)
                    cv.line(pane,(at,v),(at,v+13),gold,4,AA)
            self.feet(pane,key,j,base,c)
            if solid:
                r=self.rows[key]
                hit=0<=int(r["impact"])<=j
                clear=0<=int(r["passed"])<=j and not hit
                if -30<at<PANEL+30:
                    draw_bar(pane,at,Y,.4,S,"hit" if hit else "clear" if clear else None)
                if hit and phase=="contact":
                    ring=(at,round(Y-S*.36))
                    cv.circle(pane,ring,70,navy,9,AA)
                    cv.circle(pane,ring,70,gold,5,AA)
            if 60<=at<900:
                chip(pane,"40 cm" if solid else "MARK",at-64,Y+37,128,gold,navy,20)
            slash(pane,22,156,289,66,navy,25)
            txt(pane,f"Reads {self.rows[key]['reading_cm']} cm",164,188,32,c,.5,"BlackItalic",243)
            chip(pane,f"{j*PERIOD:.3f} s",724,156,200,white,navy,24)
            if phase in ("rise","approach"):
                if phase=="approach" and j==int(self.rows[key]["cross"]) or (
                   phase=="rise" and j in {int(self.rows[key][v]) for v in ("cross","peak_at")}):
                    chip(pane,"HOLD",748,214,145,gold,navy,21)
            line=f"{self.gap[key][j]*100:.1f} cm"
            body="FLOOR GAP"
            hue=c
            if phase=="top":
                body="PEAK GAP"
            elif phase=="cross":
                body="AT CROSSING"
            elif phase=="end":
                line="Bar hit" if n==0 else "Jump"
                body="FIRST BAR"
                hue=RED if not n else MINT
            elif phase in ("contact","pass"):
                if n==0:
                    line="Contact"
                    body="40 CM BAR"
                    hue=RED
                elif phase=="contact":
                    line="No hit"
                    body="SAME TICK"
                else:
                    line="In flight"
                    body="CROSSING"
            x=163 if n==0 else PANEL-163
            txt(pane,body,x,966,23,white,.5,"Black")
            txt(pane,line,x,1026,46,hue,.5,"BlackItalic",279)
            im[:,PANEL*n:PANEL*(n+1)]=pane
        cv.line(im,(PANEL,98),(PANEL,922),navy,10,AA)
        cv.line(im,(PANEL,110),(PANEL,922),white,2,AA)
        im[:130]=navy
        marque(im,"TIMING THE LEAP",subtitle="THE HEIGHT TEST    /    BIPED",length=722)
        txt(im,"SELECTED EXAMPLE    /    91012",786,37,24,COLD,face="Black")
        txt(im,"Solid 40 cm hurdle" if solid else "Flat track   /   no hurdle",784,87,36,white,face="BlackItalic")
        label="FREEZE" if phase in BREAKS else "¼ SPEED" if phase=="land" else "⅛ SPEED"
        chip(im,label,1531,42,327,navy,gold,28)
        lines={
          "open":("Will the higher jump always win?","One biped gets two heights on a flat track. Watch the feet."),
          "approach":("The dashed lines are markers.","Nothing at the marker can push the runner."),
          "cross":("Freeze each copy at its own torso crossing.","Compare their lowest points. Orange still touches the ground."),
          "rise":("Watch where the feet go next.","Each copy pauses as it reaches its peak."),
          "top":("Orange reaches a higher peak after the mark.","Each copy freezes at its own peak within one metre of the line."),
          "box":("Now put back the 40 cm hurdle.","Both copies get the same solid obstacle. Only the reading changes."),
          "solid":("Same track. Same policy. Same clock.","Will the orange copy get its foot out of the way in time?"),
          "contact":("Orange touches the bar at 4.220 s.","The blue copy is already moving differently."),
          "over":("Blue is still in contention.","Every part of the body must pass."),
          "pass":("Blue reaches the bar in flight.","Both feet are still behind the hurdle. Watch how they rise."),
          "land":("The final check is the landing.","Watch blue stay upright through the next step."),
          "end":("Blue clears the bar. Orange hits it.","On the flat track, orange rose higher but reached its peak later.")}
        h,sub=lines[phase]
        txt(im,h,960,973,37,white,.5,"BlackItalic",1168)
        txt(im,sub,960,1027,28,COLD,.5,"Heavy",1168)
        if phase in BREAKS:
            self.cache[phase]=im
        return im

    def make(self,preview):
        stills=list(self.index.values())+[self.index["pass"]+200]
        if preview:
            shots=[cv.resize(self.frame(i),(512,288),interpolation=cv.INTER_AREA) for i in stills]
            cv.imwrite(str(ROOT/"logs"/"preview-timing.jpg"),np.vstack([np.hstack(shots[i:i+4]) for i in (0,4)]),
                       [cv.IMWRITE_JPEG_QUALITY,96])
            for p in ("pass","contact"):
                cv.imwrite(str(ROOT/"logs"/("timing-"+p+".jpg")),self.frame(self.index[p]))
        else:
            beats=[(self.index[p],key) for p,key in zip(BREAKS,("intro","tick","tick","go",2,1,"end"))]
            encode("timing",len(self.plan),self.frame,beats,stills=stills,evidence=self.rec)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preview",action="store_true")
    Timing().make(p.parse_args().preview)
