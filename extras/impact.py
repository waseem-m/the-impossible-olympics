"""A paired physical intervention. Identical open-loop commands with/without the boxes."""
import json
import hashlib
from pathlib import Path
import argparse
import numpy as np
import mujoco as mj
from practice import ROOT, environment, actor, origin, sha, save
from running import compile_track
from meet import capsules


def compare(body,key,weights,cfg,record=None):
    # Each subsequent command comes from the solid lane. Running the same
    # command in the empty lane isolates collision mechanics from sensing.
    env=environment(cfg)
    obs,_=env.reset(options={"key":key})
    env.collect=True
    m=env.model
    empty=compile_track(body=="cat",(),0.)
    twin=mj.MjData(empty)
    twin.qpos[:]=env.data.qpos
    twin.qvel[:]=env.data.qvel
    mj.mj_forward(empty,twin)
    policy=actor(weights)
    vm,vn=mj.MjData(m),mj.MjData(empty)
    nothing=np.array([empty.geom(m.geom(i).name).id for i in env.ids])
    trace=[]
    actions=[]
    first=None
    change=None
    difference=[]
    def frame(e,tick):
        nonlocal first,change
        if tick:
            twin.ctrl[:]=e.data.ctrl
            mj.mj_step(empty,twin)
        dx=float(e.data.qpos[0]-twin.qpos[0])
        dv=float(e.data.qvel[0]-twin.qvel[0])
        difference.append((dx,dv))
        if change is None and np.max(np.abs(twin.qvel-e.data.qvel))>1e-9:
            change=tick
        if first is None and e.hits:
            first=tick
        vm.qpos[:]=e.data.qpos
        vn.qpos[:]=twin.qpos
        mj.mj_fwdPosition(m,vm)
        mj.mj_fwdPosition(empty,vn)
        trace.append((capsules(m,vm,e.ids,[0,2],[e.x0,0]),capsules(empty,vn,nothing,[0,2],[e.x0,0])))
    env.tap=frame
    frame(env,0)
    for i in range(env.limit):
        u=policy(obs)
        actions.append(u.copy())
        obs,_,end,_,_=env.step(u)
        if end or (first is not None and i*env.skip>first+round(.5/m.opt.timestep)):
            break
    if first is None or change is None:
        raise ValueError("No physical collision in this example")
    idx=env.contacts[0][0]
    # RK4 can detect a contact in an intermediate stage prior to the last
    # solver stage exposed by the API. Check the time to a single substep.
    assert abs(change-first)<=1,(change,first)
    sample=min(len(trace)-1,first+round(.1/m.opt.timestep))
    report=dict(body=body,key=key,athlete=weights.name,sha256=sha(weights),bars=env.bars,
                bar=idx+1,bar_x=env.bars[idx][0],height_cm=round(env.bars[idx][1]*100),
                dt=m.opt.timestep,contact_tick=first,velocity_change_tick=change,
                contact_step_s=(first-1)*m.opt.timestep,post_s=(sample-first)*m.opt.timestep,
                max_pre_dx=max(abs(x) for x,v in difference[:min(first,change)]),
                dvx_step_mps=difference[change][1],dx_100ms_m=difference[sample][0],
                dvx_100ms_mps=difference[sample][1],peak_sampled_normal_N=env.impacts[idx],
                n_actions=len(actions),actions_sha256=hashlib.sha256(np.asarray(actions).tobytes()).hexdigest())
    if record is not None:
        np.savez_compressed(record,pose=trace,delta=difference,commands=actions)
    env.close()
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--high",action="store_true")
    parser.add_argument("--out",type=Path,default=ROOT/"results"/"impacts")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    for name,task in (("Jolt","cat"),("Walker","walk")):
        row=compare(task,81001,origin(name),dict(task=task,parent=True,high=args.high),args.out/(task+".npz"))
        save(args.out/(task+".json"),row)
        print(json.dumps(row))

