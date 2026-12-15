"""Which foot catches? Diagnostic for choosing a biped training exercise."""
from collections import Counter
import argparse
import mujoco as mj, numpy as np
from practice import actor,environment,command
from measure import spec,export

def study(name,key,height=.36):
    file,cfg=spec("walk",name)
    policy=command(actor(file),cfg)
    e=environment(cfg)
    o,_=e.reset(options=dict(key=key,height="high",first=height))
    track=e.bars[0][0]
    d,m,v=e.data,e.model,e.view
    rows=[]
    while True:
        u=policy(o)
        o,r,end,_,_=e.step(u)
        gap=track-e.x
        if gap<=3.6:
            v.qpos[:]=d.qpos
            mj.mj_fwdPosition(m,v)
            feet=[]
            for i in e.feet:
                rad,half=m.geom_size[i,:2]
                pos=v.geom_xpos[i]
                feet.append((pos[0]-e.x0-track+abs(v.geom_xmat[i,2])*half+rad,
                             pos[2]-abs(v.geom_xmat[i,8])*half-rad))
            rows.append([e.t*e.dt,gap,*d.qvel[:2],*d.qpos[1:3],*feet[0],*feet[1],*u])
        if end or e.hits or e.clean:
            break
    status="clear" if e.clean else "fall" if e.fallen else "timeout"
    if e.hits:
        status="hit"
        for c in d.contact:
            a,b=c.geom
            if a in e.gates or b in e.gates:
                status=m.geom(b if a in e.gates else a).name
    a=np.array(rows)
    e.close()
    return status,a

def run(file,keys,verbose=False,h=.36):
    outcomes=Counter()
    peaks=[]
    for k in keys:
        tag,a=study(file,k,h)
        outcomes[tag]+=1
        if len(a):
            peaks.append([a[0,2],np.max(a[:,2]),np.max(a[:,3]),np.max(a[:,4]),
                          np.max(a[:,[7,9]].min(axis=1)),a[-1,1],a[-1,7],a[-1,9]])
        if verbose and len(a):
            print(file,k,tag,len(a))
            print("  time   gap    vx    vz     z pitch    Rx    Rz    Lx    Lz  Rhip  knee  foot  Lhip  knee  foot")
            for row in [*a[:-1:10],a[-1]]:
                print(" ".join(f"{x:5.2f}" for x in row))
    print(file,h,dict(outcomes),np.round(np.mean(peaks,axis=0),3))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("file",nargs="+")
    p.add_argument("-v",action="store_true")
    p.add_argument("-n",type=int,default=8)
    p.add_argument("--height",type=float,default=.36)
    a=p.parse_args()
    for name in a.file:
        run(name,range(90101,90101+a.n),a.v,a.height)

