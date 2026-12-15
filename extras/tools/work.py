"""Is the low jump cheaper than telling the same athlete it faces a tall bar?"""
import argparse
import csv
from functools import lru_cache
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path
from math import isclose,sqrt
from statistics import mean,stdev
import mujoco as mj
import numpy as np

from compare import KEYS,DEST,verify
from measure import spec,export
from practice import save,sha,OUT
from running import compile_track
from probe import take,CONDITIONS

ROLES=("race","teach")
TASKS=("cat","walk")
BRANCHES=("low","over")
WINDOW=2.4


@lru_cache(None)
def model(task):
    # Obstacles are stationary geoms. Only the unchanged joint transmissions
    # are needed in this independent actuator check.
    m=compile_track(task=="cat",(),0.)
    assert m.nu==6 and m.nq==m.nv==9 and m.na==0
    assert np.all(m.actuator_trntype==mj.mjtTrn.mjTRN_JOINT)
    assert np.all(m.actuator_gaintype==mj.mjtGain.mjGAIN_FIXED)
    assert np.all(m.actuator_gainprm[:,0]==1.)
    assert np.all(m.actuator_biastype==mj.mjtBias.mjBIAS_NONE)
    assert np.all(m.actuator_dyntype==mj.mjtDyn.mjDYN_NONE)
    assert np.all(m.actuator_ctrllimited) and not np.any(m.actuator_forcelimited)
    assert np.all(m.actuator_ctrlrange==np.array([-1.,1.]))
    ids=m.actuator_trnid[:,0]
    assert len(set(ids))==6 and not np.any(m.jnt_actfrclimited[ids])
    assert np.all(m.jnt_type[ids]==mj.mjtJoint.mjJNT_HINGE)
    assert np.all(m.actuator_gear[:,1:]==0)
    return m


def work(m,q,u,skip,begin,end,*,path=None):
    """q contains substep endpoints, u holds one delivered command per decision."""
    assert 0<=begin<=end<len(q) and begin%skip==end%skip==0
    ids=m.actuator_trnid[:,0]
    addresses=m.jnt_qposadr[ids]
    actions=u[begin//skip:end//skip].astype(np.float64)
    assert np.all(np.isfinite(actions)) and np.all(np.abs(actions)<=1.)
    torque=actions*m.actuator_gear[:,0]
    angle=q[begin:end+1,addresses]
    assert angle.shape==(end-begin+1,m.nu)
    delta=np.diff(angle,axis=0)
    ticks=delta*np.repeat(torque,skip,axis=0)
    # The engine supplies this same torque independently of the current
    # velocity. Check every sampled decision at its recorded pose.
    d=mj.MjData(m)
    torques=np.empty_like(torque)
    for i,a in enumerate(actions):
        d.qpos[:]=q[begin+i*skip]
        d.ctrl[:]=a
        mj.mj_forward(m,d)
        torques[i]=d.qfrc_actuator[m.jnt_dofadr[ids]]
    np.testing.assert_allclose(torques,torque,rtol=1.e-11,atol=1.e-11)
    whole=torques*np.diff(angle[::skip],axis=0)
    np.testing.assert_allclose(ticks.reshape(len(actions),skip,m.nu).sum(axis=1),whole,
                               rtol=1.e-10,atol=1.e-10)
    if path is not None:
        path.extend(np.r_[0.,np.cumsum(np.maximum(ticks,0.).sum(axis=1))].tolist())
    pos=float(np.maximum(ticks,0.).sum())
    neg=float(np.maximum(-ticks,0.).sum())
    coarser=float(np.maximum(whole,0.).sum())
    signed=float(whole.sum())
    assert isclose(pos-neg,signed,abs_tol=1.e-7) and coarser<=pos+1.e-8
    return dict(positive=pos,absorbed=neg,net=signed,coarser=coarser,
                metres=float(q[end,0]-q[begin,0]),commands=len(actions))


def pair(job):
    task,role,source,key=job
    file,cfg=spec(task,source)
    assert not cfg.get("parent") and cfg.get("link") is None
    m=model(task)
    dt=m.opt.timestep
    skip=5 if task=="cat" else 4
    branches={}
    for cond in CONDITIONS:
        if cond[0] in BRANCHES:
            row,u,_,q=take(file,cfg,key,cond,complete=True)
            assert row["height_cm"]==12 and row["collision"]==1
            assert len(q)==len(u)*skip+1 and row["complete"]
            branches[cond[0]]=row,u,q
    lo,hi=(branches[b][0] for b in BRANCHES)
    assert lo["pre"]==hi["pre"] and lo["decision"]==hi["decision"]
    seen=lo["observed"]
    at=lo["decision"]*skip if seen else 0
    limit=round(WINDOW/dt) if seen else 0
    assert limit%skip==0
    end=min(at+limit,*(len(q)-1 for _,_,q in branches.values()))
    r=dict(task=task,role=role,source=source,key=key,at=at,end=end,observed=seen,
           seconds=(end-at)*dt,short=int(end-at<limit),both=int(bool(lo["jump"] and hi["jump"])))
    for branch,(info,u,q) in branches.items():
        cumulative=[]
        values=work(m,q,u,skip,at,end,path=cumulative)
        assert isclose(cumulative[-1],values["positive"],abs_tol=1.e-8)
        # Spatial window as a secondary check, with the actual first tick
        # one metre beyond the centre and no invented intermediate pose.
        relative=q[at:end+1,0]-q[0,0]-info["bar"]-1.
        arrival=np.flatnonzero(relative>=0.)
        last=int(arrival[0]) if len(arrival) else None
        values.update(to_mark=cumulative[last] if last is not None else None,
                      time_to_mark=last*dt if last is not None else None,
                      past_mark=float(relative[last]) if last is not None else None)
        values.update({k:info[k] for k in ("pre","decision","digest","jump","hit","peak_gap","fell")})
        r.update({branch+"_"+k:v for k,v in values.items()})
    for k in ("positive","absorbed","net","coarser","metres","jump","hit","peak_gap"):
        r["diff_"+k]=r["low_"+k]-r["over_"+k]
    r["at_mark"]=int(r["both"] and all(r[b+"_to_mark"] is not None for b in BRANCHES))
    return r


def check(table,source):
    with source.open() as f:
        rows={(r["task"],r["label"],int(r["key"]),r["branch"]):r
              for r in csv.DictReader(f) if r["branch"] in BRANCHES and r["label"] in ROLES}
    assert len(table)==len(TASKS)*len(ROLES)*len(KEYS)==len(rows)//2
    for r in table:
        for b in BRANCHES:
            a=rows[r["task"],r["role"],int(r["key"]),b]
            assert a["source"]==r["source"]
            for k in ("pre","decision","digest","jump","hit","peak_gap","fell"):
                assert a[k]==str(r[b+"_"+k]),(r["task"],r["key"],b,k)


def summaries(raw):
    groups=defaultdict(list)
    for r in raw:
        groups[r["task"],r["role"]].append(r)
    for (task,role),block in sorted(groups.items()):
        for subset in ("all","both"):
            items=[r for r in block if subset=="all" or int(r["both"])]
            n=len(items)
            summary=dict(task=task,role=role,source=block[0]["source"],subset=subset,n=n,
                         observed=sum(int(r["observed"]) for r in items),
                         short=sum(int(r["short"]) for r in items))
            for k in ("positive","coarser","metres","peak_gap","jump","hit","net","absorbed"):
                for tag in ("low","over","diff"):
                    name=tag+"_"+k
                    values=[float(r[name]) for r in items]
                    summary[name]=mean(values) if n else None
                summary[k+"_se"]=stdev(values)/sqrt(n) if n>=2 else None
            summary["less_work"]=sum(float(r["diff_positive"])<0. for r in items)
            summary["duration"]=mean(float(r["seconds"]) for r in items) if n else None
            arrived=[r for r in items if int(r["at_mark"])]
            summary["both_at_mark"]=len(arrived)
            for k in ("to_mark","time_to_mark"):
                for b in BRANCHES:
                    summary[b+"_"+k]=mean(float(r[b+"_"+k]) for r in arrived) if arrived else None
                delta=[float(r["low_"+k])-float(r["over_"+k]) for r in arrived]
                summary["diff_"+k]=mean(delta) if delta else None
                summary[k+"_se"]=stdev(delta)/sqrt(len(delta)) if len(delta)>1 else None
            summary["max_past_mark"]=max((float(r[b+"_past_mark"]) for r in arrived for b in BRANCHES),default=None)
            yield summary


def main(a):
    if a.preview:
        target=a.preview
        keys=[91001,91002]
        selections={"cat":{"race":"finish/repeat/128","teach":"flying/gauge/384"},
                    "walk":{"race":"clock/steady/384","teach":"flight/focus/512"}}
    else:
        doc=verify()
        target=OUT/"checks/work"
        keys=KEYS
        selections={t:{label:src for label,task,src in doc["probes"]["cue1"]
                       if task==t and label in ROLES} for t in TASKS}
    target.mkdir(exist_ok=False,parents=True)
    jobs=[(task,role,selections[task][role],key)
          for task in TASKS for role in ROLES for key in keys]
    save(target/"plan.json",dict(jobs=jobs,seconds=WINDOW))
    with get_context("fork").Pool(a.j) as pool:
        rows=list(pool.imap(pair,jobs,chunksize=1))
    export(target/"pairs.csv",rows)
    if not a.preview:
        check(rows,DEST/"cue1/branches.csv")
    summary=list(summaries(rows))
    export(target/"summary.csv",summary)
    save(target/"done.json",dict(rows=len(rows),pairs=sha(target/"pairs.csv"),
           summary=sha(target/"summary.csv"),checked=not bool(a.preview)))
    for r in summary:
        if r["n"]:
            print(r["task"],r["role"],r["subset"],r["n"],"change J",round(r["diff_positive"],1),
                  "change m",round(r["diff_metres"],3),"short",r["short"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("-j",type=int,default=2)
    p.add_argument("--preview",type=Path)
    main(p.parse_args())

