"""One controller, one approach, controlled variation in obstacle and sensor."""
import argparse
from pathlib import Path
import hashlib
import json
from multiprocessing import get_context
import numpy as np
from practice import command,ROOT, actor, environment, sha, save
from measure import spec, judge, sample_bars, export

CM=(12,26,40)
# All reported jumps are scored on real, collidable bars. The final
# branches isolate the effect of the observation on physically flat ground.
CONDITIONS=(
    ("low",12,12,False),("mid",26,26,False),("high",40,40,False),
    ("over",12,40,False),("under",40,12,False),
    ("fixedLow",12,26,False),("fixedHigh",40,26,False),
    ("mark12",26,12,True),("mark26",26,26,True),("mark40",26,40,True),
)


def take(file,cfg,key,cond,archive=None,complete=False,gate=0,*,first_x=None,amend=None):
    name,physical,cue,ghost=cond
    env=environment(cfg)
    policy=command(actor(file),cfg)
    options=dict(key=key,height="varied",first=physical/100,cue=cue/100,ghost=ghost,gate=gate)
    if first_x is not None:
        options["first_x"]=first_x
    obs,_=env.reset(options=options)
    env.collect=True
    m,d=env.model,env.data
    at=env.bars[gate][0]
    dt=m.opt.timestep
    q=[d.qpos.copy()]
    v=[d.qvel.copy()]
    def tap(e,t):
        q.append(e.data.qpos.copy())
        v.append(e.data.qvel.copy())
    env.tap=tap
    seen=None
    actions=[]
    while True:
        if seen is None and env.next==gate and -1.6<=at-env.x<3.6:
            seen=env.t*env.skip
        # Optional sensor experiment. Recompute the entire observation at
        # the first decision with the new reading, including all products.
        if amend is not None:
            cue_now=amend(env,at,q,v,actions)
            if cue_now is not None:
                assert not env.train and gate==0 and not ghost
                env.cue=cue_now/100.
                obs=env.obs()
        a=policy(obs)
        actions.append(a)
        obs,_,end,_,_=env.step(a)
        # Early screening stops 2.4 s after the reveal. Final trials
        # run to the genuine episode stop before adjudicating contact.
        if end or (not complete and seen is not None and (env.t*env.skip-seen)*dt>=2.4):
            break
    q=np.array(q)
    v=np.array(v)
    prefix=(len(q) if seen is None else seen+1)
    pre=hashlib.sha256(q[:prefix].tobytes()+v[:prefix].tobytes()).hexdigest()
    gap,torso,floor,contacts=sample_bars(env,q)
    first=judge(env,q,gap,torso,floor,contacts)[gate]
    if ghost:
        assert gate not in env.hits and not any(j==gate for j,t in contacts)
    x=q[:,0]-env.x0-at
    near=np.flatnonzero((x>=-1.)&(x<=1.))
    # Drop anything after leaving the window for the first time.
    ahead=np.flatnonzero(x>1.)
    if len(ahead):
        near=near[near<ahead[0]]
    peak=float(max(0.,gap[near].max())) if len(near) else 0.
    crossed=first["cross"]>=0
    # A fixed-duration supplementary measure is insensitive to any later
    # attempts to pass the bar and comparable with our short screens.
    early=near[near<=(len(x)-1 if seen is None else seen+round(2.4/dt))]
    short=max(0.,float(gap[early].max())) if len(early) else 0.
    early_at=int(near[int(np.argmax(gap[near]))]) if len(near) else -1
    row=dict(key=key,branch=name,bar=at,number=gate+1,height_cm=physical,reading_cm=cue,
             collision=int(not ghost),observed=int(seen is not None),decision=-1 if seen is None else seen//env.skip,
             pre=pre,reached=int(len(near)>0),crossed=int(crossed),peak_gap=peak,
             early_gap=short,peak_at=early_at,cross=first["cross"],off=first["off"],
             landed=first["land"],passed=first["passed"],stable=first["stable"],impact=first["hit"],
             crossing_gap=float(max(0.,gap[first["cross"]])) if crossed else 0.,
             peak_torso=float(torso[near].max()) if len(near) else 0.,
             peak_rise=float(max(0.,v[near,1].max())) if len(near) else 0.,
             landing_s=first["land"]*dt if first["land"]>=0 else None,
             first_hit_s=first["hit"]*dt if first["hit"]>=0 else None,
             off_m=-float(x[first["off"]]) if first["off"]>=0 else None,
             flight=first["flight"],hit=int(first["hit"]>=0) if not ghost else None,
             clean=first["clean"] if not ghost else None,jump=first["jump"] if not ghost else None,
             fell=int(env.fallen),duration=env.t*env.dt,complete=int(complete),digest=hashlib.sha256(q.tobytes()+v.tobytes()).hexdigest())
    if archive is not None:
        np.savez_compressed(archive,q=q,v=v,cmd=actions,torso=torso,gap=gap,floor=floor,
                            marker=at,dt=dt,appearance=-1 if seen is None else seen)
    env.close()
    return row,np.array(actions),int(first["hit"]),q


def paired(job):
    label,task,name,key,folder,fast,*extended=job
    complete=extended[0] if extended else False
    gate=extended[1] if len(extended)>1 else 0
    path,cfg=spec(task,name)
    raw={}
    for cond in CONDITIONS:
        if fast and cond[0] in ("fixedLow","fixedHigh","over","mid","mark26"):
            continue
        dest=None if folder is None else folder/f"{task}-{key}-{cond[0]}.npz"
        raw[cond[0]]=take(path,cfg,key,cond,dest,complete,gate)
    assert len({x[0]["pre"] for x in raw.values()})==1
    # Correct and incorrect height on the same high obstacle. Compare
    # commands only up to the earlier impact so contact cannot explain it.
    a,u,i,q=raw["high"]
    b,w,j,r=raw["under"]
    stop=min([k for k in (i,j) if k>=0]+[len(q)-1,len(r)-1])
    skip=5 if task=="cat" else 4
    pre_contact=min(len(u),len(w),stop//skip)
    different=np.max(np.abs(u[:pre_contact]-w[:pre_contact]),axis=1)>1.e-6
    where=np.flatnonzero(different)
    begin=int(where[0]) if len(where) else None
    if begin is not None:
        assert begin>=a["decision"]>=0
    if cfg.get("range_only") or cfg.get("blind") or cfg.get("parent"):
        assert raw["mark12"][0]["digest"]==raw["mark40"][0]["digest"] and begin is None
    rows=[dict(label=label,task=task,source=name,**xx[0]) for xx in raw.values()]
    effect=dict(label=label,task=task,source=name,key=key,number=gate+1,observed=a["observed"],
                first_action_delta=begin,control_response=int(begin is not None),
                first_contact_tick=stop if (i>=0 or j>=0) else None,
                marker_gap_difference=raw["mark40"][0]["peak_gap"]-raw["mark12"][0]["peak_gap"],
                marker_torso_difference=raw["mark40"][0]["peak_torso"]-raw["mark12"][0]["peak_torso"],
                marker_floor_cross_difference=raw["mark40"][0]["crossing_gap"]-raw["mark12"][0]["crossing_gap"],
                high_clean_difference=a["clean"]-b["clean"],
                high_jump_difference=a["jump"]-b["jump"])
    for name in ("mark12","mark40"):
        mark=raw[name][0]
        effect[name+"_reached"]=mark["reached"]
        effect[name+"_crossed"]=mark["crossed"]
    effect["early_gap_difference"]=raw["mark40"][0]["early_gap"]-raw["mark12"][0]["early_gap"]
    if not fast:
        low=raw["low"][0]
        effect["low_jump_difference"]=low["jump"]-raw["over"][0]["jump"]
        effect["high_fixed_difference"]=a["jump"]-raw["fixedHigh"][0]["jump"]
        effect["low_fixed_difference"]=low["jump"]-raw["fixedLow"][0]["jump"]
        effect["clean_pair"]=int(a["jump"] and low["jump"])
        effect["real_gap_difference"]=a["peak_gap"]-low["peak_gap"]
    return rows,effect


def group(entries,keys,folder,workers=4,fast=False,retain=False,complete=False,gate=0):
    entries=list(entries)
    keys=tuple(keys)
    assert entries and keys and len(set(keys))==len(keys)
    assert not retain or len({task for _,task,_ in entries})==len(entries)
    assert len({(label,task) for label,task,_ in entries})==len(entries)
    folder.mkdir(parents=True,exist_ok=False)
    save(folder/"plan.json",dict(entries=entries,keys=keys,fast=fast,complete=complete,gate=gate,
        conditions=CONDITIONS,weights={source:sha(spec(task,source)[0]) for _,task,source in entries}))
    jobs=[(label,task,name,k,folder if retain else None,fast,complete,gate) for label,task,name in entries for k in keys]
    with get_context("fork").Pool(min(workers,len(jobs))) as pool:
        rows,delta=zip(*pool.map(paired,jobs,chunksize=1))
    export(folder/"branches.csv",[row for block in rows for row in block])
    export(folder/"paired.csv",delta)
    save(folder/"done.json",dict(pairs=len(delta),branches=sum(map(len,rows)),
            paired=sha(folder/"paired.csv"),raw=sha(folder/"branches.csv")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("task",choices=["cat","walk"])
    p.add_argument("athlete")
    p.add_argument("--key",type=int,default=81001)
    p.add_argument("--n",type=int,default=1)
    p.add_argument("-j",type=int,default=2)
    p.add_argument("--fast",action="store_true")
    p.add_argument("--retain",action="store_true")
    p.add_argument("--complete",action="store_true")
    p.add_argument("--bar",type=int,choices=range(1,8),default=1)
    a=p.parse_args()
    group([(a.task,a.task,a.athlete)],range(a.key,a.key+a.n),a.out,a.j,a.fast,a.retain,a.complete,a.bar-1)

