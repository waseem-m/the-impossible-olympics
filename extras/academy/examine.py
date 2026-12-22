"""Repeated, paired, frozen exams. Output shards are exclusive per student seed."""
from argparse import ArgumentParser
import csv
from itertools import product
import json
from multiprocessing import get_context
from time import monotonic

import numpy as np
from academy.environment import EXAMS, STILL, OUT, HOME, layout
from academy.exam import trial, centres, RADII, first, TICK
from academy.train import sha
from academy.timetable import ARMS, snapshots, plan
from geometry import distance
from measure import sample_bars, judge
from tools.between import sweep

SEEDS = tuple(range(3301,3317))
CURVE = tuple(range(0,129,8))
PASSKEYS = range(330000,330096)
PROBE = PASSKEYS[:24]
NOVEL = range(331002,331050)
SHIFT = ("tour","long","endure")


def menu(arm,seed):
    """Each (unit, task) is examined once per key. Include exact lesson boundaries."""
    tests = {(u,t):PROBE for u,t in product(CURVE,EXAMS)}
    for t in SHIFT:
        tests[128,t] = NOVEL
    if arm in ("academy","no-up","run-first","revisit"):
        for u in (4,12,28,36,52) if arm!="revisit" else (3,9,21,27,39,48):
            for t in EXAMS:
                tests[u,t] = PROBE
        if arm=="run-first":
            for u in (16,20):
                for t in EXAMS:
                    tests[u,t] = PROBE
        if arm=="revisit":
            order = plan(arm,seed)
            for start in range(52,128,10):
                for u in (start,start+2):
                    for t in set(order[start:start+2]) | {"race"}:
                        tests[u,t] = PROBE
    for u in (64,128):
        tests[u,"race"] = PASSKEYS
    assert all(u in snapshots(arm) for u,t in tests)
    return tests


def roster(group,seed,slots):
    for arm in ARMS:
        student = OUT/group/f"{arm}-{seed}"
        for (u,t),keys in sorted(menu(arm,seed).items()):
            path = student/f"{slots*u//128}.pt"
            for k in keys:
                yield path,arm,u,t,k


def safety(e,q,bs):
    """Additional robustness check. Interpolate joint coordinates between samples."""
    axes = centres(q)
    state, mm = "separated", np.inf
    for b in bs:
        x,h = b["x"],b["height"]
        d = distance(axes,RADII,x,h)
        a = sweep("walk",q,x,h,d)
        mm = min(mm,a["sampled_mm"])
        if a["interpolation"]=="overlap" or state=="separated":
            state = a["interpolation"]
    return state,round(mm,5)


def passage(q,b):
    """Speeds at the first obstacle, only where the corresponding track is traversed."""
    x = b["x"]
    t0,t1,t2,t3 = (first(q[:,0]>=x+d) for d in (-2.,-1.,0.,1.))
    def speed(a,c):
        return round(1./((c-a)*TICK),5) if 0<=a<c else None
    return speed(t0,t1),speed(t1,t2),speed(t2,t3)


def examine(job):
    path,arm,u,t,k = job
    result,bs,e = trial(path,t,k)
    q = e.trace[:result["stop"]+1]
    assert np.isfinite(q).all()
    assert e.bars==layout(t,k)
    assert all(x["jump"]<=x["clean"] and x["jump"]<=x["stable"] for x in bs)
    if bs:
        assert 0<=result["prefix"]<=result["jumps"]<=len(bs)
        assert bool(result["success"])==(result["prefix"]==len(bs) and result["fall"]<0
                                          and q[-1,0]>=e.line)
    start = end = after = safety_flag = margin = audit = ""
    if bs:
        start,end,after = passage(q,bs[0])
        if u==128 and t=="race":
            if result["success"]:
                safety_flag,margin = safety(e,q,bs)
            if k==PASSKEYS.start:
                # Separate MuJoCo forward-kinematics replay of every finalist on key one.
                other = judge(e,q,*sample_bars(e,q))
                assert [b["jump"] for b in bs]==[b["jump"] for b in other]
                audit = "match"
    standing = quiet = steady = ""
    if t in STILL and result["fall"]<0:
        tail = q[-201:]
        assert len(tail)==201
        standing = int(np.max(abs(tail[:,0]))<.6)
        quiet = int(np.max(abs(tail[20:,0]-tail[:-20,0]))<.032)
        steady = int(np.max(abs(tail[:,2]))<.45)
        assert (standing*quiet*steady)==result["rest"]
    return dict(arm=arm,unit=u,**result,zone=standing,slow=quiet,steady=steady,
                approach=start,last_m=end,exit=after,sweep=safety_flag,mm=margin,audit=audit)


def assess(group,seed,slots,workers,output):
    assert slots>0 and slots%128==0
    jobs = list(roster(group,seed,slots))
    assert len(set(jobs))==len(jobs)
    paths = sorted({j[0] for j in jobs})
    for p in {p.parent for p in paths}:
        assert (p/"complete.json").exists()
        assert len(json.loads((p/"setup.json").read_text())["order"])==slots
    stamps = {str(p.relative_to(OUT)):sha(p) for p in paths}
    stamps.update({p:sha(HOME/p) for p in ("exam.py","examine.py","environment.py")})
    total = len(jobs)
    start = monotonic()
    output.mkdir(exist_ok=True,parents=True)
    name = output/f"{seed}.csv"
    with name.open("x") as f, get_context("fork").Pool(workers) as pool:
        for i,r in enumerate(pool.imap(examine,jobs,chunksize=12),1):
            if i==1:
                w = csv.DictWriter(f,fieldnames=list(r),lineterminator="\n")
                w.writeheader()
            w.writerow(r)
            if i%1500==0 or i==total:
                f.flush()
                print(group,seed,i,total,round(monotonic()-start,1),flush=True)
    stamps[name.name] = sha(name)
    with name.with_suffix(".json").open("x") as f:
        json.dump(stamps,f,indent=2)


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("group")
    p.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    p.add_argument("--slots",type=int,required=True)
    p.add_argument("--workers",type=int,default=10)
    p.add_argument("--output")
    a = p.parse_args()
    for seed in a.seeds:
        assess(a.group,seed,a.slots,a.workers,OUT/(a.output or a.group+"-exams"))
