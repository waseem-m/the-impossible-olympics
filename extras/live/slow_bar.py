"""Magnified teaching example using a real full-race recording."""
import argparse
from pathlib import Path
import json
import cv2 as cv
import numpy as np
from extra_meet import Ticket,Lane,entrant,plain
from movies_extra import encode,individual,FPS
from lens_extra import chip,typefit,navy,gold,white,MINT,RED,slash
from practice import OUT,ROOT


def draw_clip(t,source,name,bar_number,dest,preview=False,check=None):
    # A user-set height is the middle physical lane of the classroom lab.
    lane=Lane(t,entrant(name,"Practice",t.task,source),1)
    while not lane.done:
        lane.sample(0)
    if check:
        data=json.loads(check.with_suffix(".json").read_text())
        assert data["source"]==source
        assert data["result"]["digest"]==lane.info["digest"]
        assert lane.detail==data["bars"]
        with np.load(check.with_suffix(".npz")) as z:
            np.testing.assert_array_equal(z["qpos"],lane.q)
    b=lane.detail[bar_number-1]
    assert b["jump"]==1
    gap=b["gap"]
    off=b["off"]
    j0=max(0,off-round(.81/lane.dt))
    j1=min(len(lane.q)-1,b["land"]+round(.61/lane.dt))
    assert b["check"]<=j1
    lane.name=f"{name}  /  {round(100*b['height'])} cm"
    phase=max(0,b["cross"])
    advance=1/(4*FPS*lane.dt)
    pre=[round(j0+i*advance) for i in range(round((phase-j0)/advance))]
    post=[round(phase+i*advance) for i in range(round((j1-phase)/advance))]
    ticks=pre+[phase]*56+post+[j1]*119
    pause=len(pre)
    end=len(ticks)-119
    cache={}
    def shot(i):
        tag="FREEZE" if pause<=i<pause+56 or i>=end else "¼ SPEED"
        j=ticks[i]
        if (j,tag) in cache:
            return cache[j,tag]
        im=individual(lane,bar_number-1,j,name,f"{tag}   /   {t.key}")
        chip(im,"SELECTED EXAMPLE",950,22,424,gold,navy,26)
        if i>=end:
            msg="Finished the full race" if lane.info["finish"] else f'Fell later at {lane.info["seconds"]:.2f} s'
            slash(im,1070,738,880,123,navy,53)
            typefit(im,msg,1496,775,36,white,.5,"BlackItalic",690)
            typefit(im,f'{lane.info["jumps"]} verified out of {len(lane.detail)}   /   {lane.info["metres"]:.2f} metres',1496,825,26,gold,.5,"Black",641)
        if tag=="FREEZE":
            cache[j,tag]=im
        return im
    ix=[0,pause-26,pause,pause+105,end-24,end+14]
    if preview:
        frames=[cv.resize(shot(i),(496,279),interpolation=cv.INTER_AREA) for i in ix]
        cv.imwrite(str(ROOT/"logs"/("preview-"+dest+".jpg")),np.vstack([np.hstack(frames[i:i+3]) for i in (0,3)]))
    else:
        encode(dest,len(ticks),shot,[(0,"intro"),(pause,1),(end,"end")],stills=ix,
               evidence=dict(ticket=plain(vars(t)),source=source,ticks=ticks,bar=bar_number,
                             sha256=lane.row["sha256"],result=lane.info,bars=lane.detail))
    lane.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preview",action="store_true")
    p.add_argument("--event",choices=("walk","cat"),default="walk")
    p.add_argument("--key",type=int,default=90103)
    p.add_argument("--initial-cm",type=int,default=32)
    p.add_argument("--source",default="height2/up/864")
    p.add_argument("--number",type=int,default=1)
    p.add_argument("--out",default="first-walk")
    a=p.parse_args()
    ticket=Ticket(a.event,a.key,lab=1 if a.initial_cm else 0,middle_cm=a.initial_cm or 26)
    check=OUT/"examples"/"first-walk"/"up" if a.out=="first-walk" else None
    draw_clip(ticket,a.source,"Biped" if a.event=="walk" else "Cat",a.number,a.out,a.preview,check)

