"""Frozen exams. All time offsets below count 2 ms physics samples."""
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from time import monotonic
import argparse
import csv
import numpy as np
from academy.environment import Lesson, OUT, EXAMS, STILL, DT
from actors import actor
from geometry import distance
from measure import interval, judge

RADII = np.array([.05,.05,.04,.06,.05,.04,.06])
TICK = DT/4


def centres(q):
    """Exact planar capsule axes for the shipped walker2d.xml, checked against MuJoCo."""
    def leg(theta, length):
        return length*np.stack((np.sin(theta),np.cos(theta)),axis=-1)
    torso = q[:,:2]
    spine = leg(q[:,2],.2)
    hip = torso-spine
    axes = [(torso+spine,hip)]
    for s in (3,6):
        thigh = q[:,2]-q[:,s]
        shin = thigh-q[:,s+1]
        sole = shin-q[:,s+2]
        knee = hip-leg(thigh,.45)
        heel = knee-leg(shin,.5)
        toe = heel+leg(sole+np.pi/2,.2)
        axes.extend([(hip,knee),(knee,heel),(heel,toe)])
    return np.asarray(axes).transpose(2,0,1,3)


def geometry(q):
    axes = centres(q)
    base = axes[...,1].min(axis=2)-RADII
    feet = base[:,[3,6]]<0.
    trailing = (axes[...,0].min(axis=2)-RADII).min(axis=1)
    return axes,base.min(axis=1),feet,trailing


def first(mask):
    ok = np.flatnonzero(mask)
    return int(ok[0]) if len(ok) else -1


def final_rest(q):
    # Last 0.4 s, 40 ms torso displacements. A single quiet tick cannot pass.
    tail = q[-201:]
    if len(tail)<201:
        return False
    return (np.max(abs(tail[:,2]))<.45 and np.max(abs(tail[:,0]))<.6
            and np.max(abs(tail[20:,0]-tail[:-20,0]))/.04<.8)


def vertical(q, gap, floor):
    peak = jump = 0
    apex = 0.
    off = land = -1
    in_air = gap>=.015
    # Look for one whole-body flight around the requested jump time.
    for i in np.flatnonzero(in_air & ~np.r_[False,in_air[:-1]]):
        i = int(i)
        if not floor[:i].any():
            continue
        _,end = interval(in_air,i)
        window = gap[max(i,220):min(end+1,701)]
        if not len(window):
            continue
        j = first(floor[end+1:])
        high = float(q[i:end+1,1].max())
        if window.max()>peak:
            peak = float(window.max())
            apex,off,land = high,i,(end+1+j if j>=0 else -1)
        if (end-i>=40 and window.max()>=.15 and high>=1.29 and 0<=j<125
                and end+1+j+100<len(q) and np.max(abs(q[i:end+1+j+101,0]))<.6):
            jump = 1
    return jump,peak,apex,off,land


def adjudicate(e):
    raw = e.trace[:e.stop+1]
    fall = first((raw[:,1]<=.8)|(raw[:,1]>=2.)|(abs(raw[:,2])>=1.))
    stop = fall if fall>=0 else e.stop
    q = raw[:stop+1]
    full = fall<0 and stop==e.limit*4
    x = float(q[-1,0])
    rest = int(full and final_rest(q))
    bars = []
    jump = peak = apex = changes = late = leads = 0
    at = land = hit = -1
    time = None
    passed = 0
    status = "fall" if fall>=0 else "miss"
    if e.static and not e.jump:
        success = bool(rest)
    else:
        p,gap,feet,edge = geometry(q)
        floor = feet.any(axis=1)
        support = (feet[:,0].astype(int)-feet[:,1].astype(int))
        # At least 32 ms of one-foot geometric support before counting a switch.
        sums = np.convolve(support,np.ones(16),mode="valid")
        changes = int(np.count_nonzero(np.diff(sums[abs(sums)==16])))
        if e.jump:
            jump,peak,apex,at,land = vertical(q,gap,floor)
            success = bool(rest and jump)
        elif e.skill in ("run","endure"):
            # Geometric lead switches. These are not force measurements.
            sep = p[:,3,:,0].mean(axis=1)-p[:,6,:,0].mean(axis=1)
            lead = support*(sep*support>=.1)
            def switches(arr):
                block = np.convolve(arr,np.ones(16),mode="valid")
                return int(np.count_nonzero(np.diff(block[abs(block)==16])))
            leads = switches(lead)
            late = switches(lead[-round(e.limit*.25)*4:])
            success = bool(full and x>=e.limit*DT*2)
        else:
            e.passages = []
            contacts = []
            closest = []
            for j,(where,h) in enumerate(e.bars):
                cross = first(edge>where+.055)
                if cross!=-1:
                    e.passages.append((j,cross))
                margin = None
                if e.skill!="stride":
                    t = np.flatnonzero(abs(q[:,0]-where)<1.6)
                    if len(t):
                        distances = distance(p[t],RADII,where,h)
                        margin = float(distances.min())
                        i = first(distances.min(axis=1)<-1e-9)
                        if i>=0:
                            contacts.append((j,int(t[i])))
                closest.append(margin)
            e.contacts = [(j,t) for j,t in e.contacts if t<=stop]
            e.fallen = fall>=0
            bars = judge(e,q,gap,q[:,1],floor,contacts)
            for b,d in zip(bars,closest):
                b["margin"] = d
                if b["hit"]>=0:
                    hit = b["hit"] if hit<0 else min(hit,b["hit"])
            for b in bars:
                if not b["jump"]:
                    break
                passed += 1
            jump = sum(b["jump"] for b in bars)
            success = bool(fall<0 and x>=e.line and passed==len(bars))
            if success:
                time = stop
            elif hit>=0:
                status = "contact"
            elif fall<0:
                status = "timeout" if x<e.line else "invalid"
            at,land = bars[0]["off"],bars[0]["land"]
            peak,apex = bars[0]["gap"],bars[0]["apex"]
    if success:
        status = "pass"
    return dict(key=e.key,skill=e.skill,success=int(success),status=status,stop=stop,
                finish=time,metres=round(x,5),fall=fall,hit=hit,rest=rest,jumps=jump,
                prefix=passed,peak=round(peak,5),apex=round(apex,5),off=at,land=land,
                supports=changes,leads=leads,late=late,
                exposed=int(e.skill=="recover" and stop>e.push_t*4)),bars


@lru_cache(maxsize=1)
def lane():
    return Lesson(record=True)


def trial(path, task, key, **kwargs):
    e = lane()
    obs = e.begin(task,key,**kwargs)
    act = actor(path)
    while not e.stop:
        e.advance(act(obs))
        if e.bars and e.next<len(e.bars) and e.x>e.bars[e.next][0]:
            # Repeat training's 8 ms whole-body sensor handoff, without the reward.
            e.geometry()
            a,ids = e.view,e.ids
            if np.min(a.geom_xpos[ids,0]-abs(a.geom_xmat[ids,2])*e.halves-e.radii)>e.bars[e.next][0]+.055:
                e.next += 1
        obs = e.obs()
    row,bars = adjudicate(e)
    return row,bars,e


def eval_case(job):
    path, task, key = job
    row,bars,_ = trial(path, task, key)
    info = dict(arm=path.parent.name.rsplit("-",1)[0],seed=int(path.parent.name.rsplit("-",1)[1]),
                slot=int(path.stem),key=key,skill=task)
    return {**info,**row},[{**info,**b} for b in bars]


def write(stem, jobs, workers):
    start = monotonic()
    total = len(jobs)
    assert total>0 and len(set(jobs))==total
    with stem.with_suffix(".csv").open("x") as f, stem.with_suffix(".bars.csv").open("x") as g, \
            get_context("fork").Pool(workers) as pool:
        w = z = None
        for i,(r,bs) in enumerate(pool.imap(eval_case,jobs,chunksize=4),1):
            if not w:
                w = csv.DictWriter(f,fieldnames=list(r),lineterminator="\n")
                w.writeheader()
            w.writerow(r)
            if bs and not z:
                z = csv.DictWriter(g,fieldnames=list(bs[0]),lineterminator="\n")
                z.writeheader()
            if bs:
                z.writerows(bs)
            if i%500==0 or i==total:
                f.flush()
                g.flush()
                print(stem.name,i,total,round(monotonic()-start,1),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("group")
    parser.add_argument("name")
    parser.add_argument("start",type=int)
    parser.add_argument("n",type=int)
    parser.add_argument("--slots",type=int,nargs="+",required=True)
    parser.add_argument("--tasks",nargs="+",default=list(EXAMS))
    parser.add_argument("--arms",nargs="+")
    parser.add_argument("--workers",type=int,default=10)
    a = parser.parse_args()
    paths = sorted(p.parent for p in (OUT/a.group).glob("*/setup.json"))
    jobs = []
    for folder in paths:
        arm = folder.name.rsplit("-",1)[0]
        if a.arms and arm not in a.arms:
            continue
        for s in a.slots:
            path = folder/f"{s}.pt"
            assert path.exists(), path
            for skill in a.tasks:
                task = arm if skill=="own" else skill
                jobs.extend((path,task,k) for k in range(a.start,a.start+a.n))
    write(OUT/a.name,jobs,a.workers)


if __name__ == "__main__":
    main()
