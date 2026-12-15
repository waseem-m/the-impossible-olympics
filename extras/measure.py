"""Frozen-policy evaluation. A race is one reset, one deterministic run and one stop."""
from pathlib import Path
from functools import lru_cache
import json
import csv
import hashlib
import numpy as np
import mujoco as mj
from practice import command,ROOT, OUT, actor, origin, environment, sha
from walk import FootSensor,summarize
from running import EVENTS
from meet import capsules

STANDARD={"cat":"Jolt","walk":"Walker","physics":"Walker","pool":"COM"}


def spec(task,name):
    if name.startswith("no-alert/"):
        file,cfg=spec(task,name.removeprefix("no-alert/"))
        if task!="physics" or not cfg.get("alert"):
            raise ValueError("No announcement channel to silence")
        return file,dict(cfg,disabled_warning=True)
    if name.startswith(("fixed-gauge/","low-gauge/","tall-gauge/")):
        mode,src=name.split("/",1)
        file,cfg=spec(task,src)
        if task not in ("cat","walk") or cfg.get("parent") or cfg.get("range_only") or cfg.get("blind") or "constant_cm" in cfg:
            raise ValueError("No variable height channel to silence")
        return file,dict(cfg,constant_cm={"fixed-gauge":26,"tall-gauge":40,"low-gauge":12}[mode])
    if name in ("Blitz","Atlas","Jolt","Walker","COM","Root"):
        return origin(name),dict(task=task,parent=True,root=name=="Root",high=task in ("cat","walk"))
    f=OUT/(name+".pt")
    cfg=json.loads((f.parent/"config.json").read_text())["cfg"]
    if task!=cfg["task"]:
        raise ValueError("Wrong body for "+name)
    return f,cfg


def interval(mask,j):
    if j<0 or j>=len(mask) or not mask[j]:
        return None
    left=np.flatnonzero(~mask[:j])
    right=np.flatnonzero(~mask[j:])
    return (int(left[-1]+1) if len(left) else 0,
            int(j+right[0]-1) if len(right) else len(mask)-1)


def sample_bars(e,states):
    """Rebuild exact end-point poses without affecting integrator warm starts.

    Require at least 1.5 cm between every capsule and the floor. Distinct
    from the simple, solver-reported contacts in the Live obstacle counters.
    """
    m=e.model
    data=mj.MjData(m)
    n=len(states)
    floor=np.zeros(n,bool)
    extra=set()
    gap=np.empty(n)
    torso=np.empty(n)
    feet=set(map(int,e.feet))
    contacts=[]
    for t,row in enumerate(states):
        data.qpos[:]=row
        mj.mj_fwdPosition(m,data)
        # Iterating a MuJoCo list to exhaustion can materialise a costly
        # end-of-list exception. Visit exactly the ncon active contacts.
        for j in range(data.ncon):
            a,b=map(int,data.contact[j].geom)
            if (a==e.fid and b in feet) or (b==e.fid and a in feet):
                floor[t]=True
            idx=e.gates.get(a,e.gates.get(b))
            if idx is not None and idx not in extra:
                extra.add(idx)
                contacts.append((idx,t))
        gap[t]=np.min(data.geom_xpos[e.ids,2]-abs(data.geom_xmat[e.ids,8])*e.halves-e.radii)
        torso[t]=data.geom_xpos[e.ids[0],2]
    return gap,torso,floor,contacts


def judge(e,states,gap,torso,floor,contacts):
    """A real flight through the first crossing, clean passage and a stable landing."""
    dt=e.model.opt.timestep
    x=states[:,0]-e.x0
    airborne=gap>=.015
    con=dict(contacts)
    for j,t in e.contacts:
        con[j]=min(con.get(j,t),t)
    passed=dict(e.passages)
    ans=[]
    for j,(where,h) in enumerate(e.bars):
        try_cross=np.flatnonzero(x>=where)
        mid=int(try_cross[0]) if len(try_cross) else -1
        span=interval(airborne,mid)
        flight=0.
        land=check=off=-1
        peak=lift=0.
        stable=False
        if span:
            off,end=span
            flight=(end-off)*dt
            peak=float(torso[off:end+1].max())
            lift=float(gap[off:end+1].max())
            landings=np.flatnonzero(floor[end+1:])
            if len(landings):
                land=end+1+int(landings[0])
                check=land+round(.20/dt)
                # A fall *on* the 200 ms endpoint is still a failed landing.
                # Walker can fall at its height bound with zero pitch.
                stable=(check<len(states) and (land-end)*dt<=.25 and
                        (e.cat or check<len(states)-1 or not e.fallen) and
                        np.max(abs(states[off:check+1,2]))<(1.35 if e.cat else 1.))
        clean=j in passed and j not in con
        jump=bool(clean and stable and flight>=.08 and np.any(floor[:max(0,off)]))
        ans.append(dict(bar=j+1,x=where,height=h,cross=mid,hit=con.get(j,-1),
                        passed=passed.get(j,-1),clean=int(clean),jump=int(jump),
                        off=off,land=land,check=check,stable=int(stable),flight=flight,
                        gap=lift,apex=peak,force=e.impacts.get(j,0.)))
    return ans


def body_metrics(e,q,trace,forces,full=True):
    d=e.data
    finish=int(e.t==e.limit and not e.fallen)
    row=dict(seconds=round(e.t*e.dt,6),finish=finish,metres=e.x)
    details=[]
    if e.cfg["task"]=="pool":
        xy=np.array(trace)
        row.update(root=e.root,root_bias=e.root-e.x,drift=e.lateral,
                   rms_drift=float(np.mean(xy[:,1]**2)**.5),max_drift=float(abs(xy[:,1]).max()))
        return row,details
    if not e.cat:
        if full:
            samples=np.asarray(forces)
            gait=summarize(samples)
            if e.limit>2500:
                start=e.limit-2500
                gait["late"]=summarize(samples[start:])["late"] if len(samples)>start else 0
            row.update(**gait)
            row["goal"]=int(finish and e.x>=50. and gait["changes"]>=20 and gait["late"]>=4)
        qx=np.asarray(trace)
        for t in (5,10,12,14,15,20):
            row["x"+str(t)]=float(qx[min(round(t/e.dt),len(qx)-1)])
        row["post2"]=row["x14"]-row["x12"]
        if e.seconds!=20 or len(e.plan)>1:
            # Use the actual scheduled restoration, including the medley
            # and time-shift checks. In a manual exhibition the timeline
            # determines whether this scheduled split is a real recovery.
            b=e.plan[-1][0] if len(e.plan)>1 else e.limit*3//5
            row["post2"]=float(qx[min(b+250,len(qx)-1)]-qx[min(b,len(qx)-1)])
            if len(e.plan)==4:
                row["x17"]=float(qx[min(17*125,len(qx)-1)])
    if e.bars:
        states=np.asarray(q)
        row.update(contacts=len(e.hits),solver_clean=e.clean,passed=len(e.passed),clean=e.clean)
        row["upright"]=float((abs(states[:,2])<1.35).mean())
        if full:
            gap,torso,floor,contacts=sample_bars(e,states)
            details=judge(e,states,gap,torso,floor,contacts)
            row.update(clean=sum(r["clean"] for r in details),hits=sum(r["hit"]>=0 for r in details),
                       jumps=sum(r["jump"] for r in details),longest=max(r["flight"] for r in details),
                       max_gap=float(gap.max()),max_torso=float(torso.max()))
            row["all_jumps"]=int(row["jumps"]==len(details) and finish)
    return row,details


def trial(file,cfg,key,event,height=None,seconds=20,full=True,record=None,override=None):
    e=environment(cfg,seconds)
    policy=command(actor(file),cfg)
    pool=cfg["task"]=="pool"
    walk=cfg["task"] in ("walk","physics")
    options={"key":key,"event":event}
    if height is not None:
        options["height"]=height
    if override:
        options.update(override)
    o,_=e.reset(options=options)
    m,d=e.model,e.data
    e.collect=True
    sensor=FootSensor(m) if walk and full else None
    q=[d.qpos.copy()]
    v=[d.qvel.copy()]
    forces=[]
    actions=[]
    delivered=[]
    trace=[(0.,0.) if pool else 0.]
    if not pool and ((e.bars and full) or record is not None):
        def tap(env,tick):
            q.append(d.qpos.copy())
            if record is not None:
                v.append(d.qvel.copy())
        e.tap=tap
    if pool and record is not None:
        twin=mj.MjData(m)
        twin.qpos[:]=d.qpos
        twin.qvel[:]=d.qvel
        mj.mj_forward(m,twin)
    hasher=hashlib.sha256()
    total=0.
    while True:
        u=policy(o)
        actions.append(u)
        o,r,done,_,_=e.step(u)
        for item in (u,d.ctrl,d.qpos,d.qvel):
            hasher.update(item.tobytes())
        if record is not None:
            delivered.append(d.ctrl.copy())
        if not pool and e.tap is None:
            q.append(d.qpos.copy())
        if pool and record is not None:
            twin.ctrl[:]=u
            for _ in range(4):
                mj.mj_step(m,twin)
                q.append(twin.qpos.copy())
                v.append(twin.qvel.copy())
            assert np.array_equal(d.qpos,twin.qpos) and np.array_equal(d.qvel,twin.qvel)
        total+=r
        if sensor is not None:
            # Body-weight thresholds use each world's actual weight.
            sensor.weight=m.body_mass.sum()*abs(m.opt.gravity[2])
            forces.append(sensor.read(d)[:3])
        trace.append((e.x,e.lateral) if pool else e.x)
        if done:
            break
    assert abs(float(d.time)-e.t*e.dt)<1e-8 and e.t<=e.limit
    assert np.isfinite(o).all() and np.isfinite((e.x,total)).all()
    row,details=body_metrics(e,q,trace,forces,full)
    row.update(key=key,event=event,reward=float(total),saturation=float((np.abs(actions)>=1).mean()),
               effort=float((np.asarray(actions)**2).sum(axis=1).mean()),digest=hasher.hexdigest())
    if record is not None:
        assert len(q)==len(v)==round(d.time/m.opt.timestep)+1
        np.savez_compressed(record,qpos=q,qvel=v,actions=actions,ctrl=delivered,
                            metres=trace,forces=forces,dt=m.opt.timestep,
                            bars=[] if pool else e.bars,plan=[] if pool else e.plan)
    e.close()
    return row,details


def assess(args):
    tag,task,name,key,event,height,seconds,full=args
    path,cfg=spec(task,name)
    row,bars=trial(path,cfg,key,event,height,seconds,full)
    meta=dict(label=tag,task=task,source=name,level=height or "",duration=seconds,
              key=key,event=event)
    return dict(**meta,**{k:v for k,v in row.items() if k not in meta}),[dict(**meta,**b) for b in bars]


def export(path,rows):
    if rows:
        keys=dict.fromkeys(k for r in rows for k in r)
        with Path(path).open("x",newline="") as f:
            w=csv.DictWriter(f,fieldnames=keys)
            w.writeheader()
            w.writerows(rows)

