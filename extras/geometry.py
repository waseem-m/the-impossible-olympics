"""Independent 2D capsule vs box audit on physics ticks, never used for learning."""
import json
from pathlib import Path
import numpy as np
import mujoco as mj
from practice import OUT,environment
from measure import export


def distance(points,radii,where,h):
    """Distance from the centreline segment to a solid rectangle, minus radius.

    Time, body, endpoint, Cartesian coordinate. Each plane of motion is in
    the lateral extent of its own bar. The intersection test uses the axes
    of the box and the normal to the segment. A disjoint closest pair has
    an endpoint on the segment or a corner on the rectangle.
    """
    box=np.array([.055,h/2.])
    a=points[...,0,:]-[where,h/2]
    b=points[...,1,:]-[where,h/2]
    s=b-a
    d=(a+b)/2
    normal=s[...,::-1]*[-1.,1.]
    inside=(np.abs(d)<=box+np.abs(s)/2).all(axis=-1)&(
        abs((d*normal).sum(axis=-1))<=(abs(normal)*box).sum(axis=-1))
    sq=lambda a:(a*a).sum(axis=-1)
    val=np.minimum(sq(np.maximum(np.abs(a)-box,0)),sq(np.maximum(np.abs(b)-box,0)))
    den=np.maximum(sq(s),1e-30)
    for signs in ((1,1),(1,-1),(-1,-1),(-1,1)):
        r=box*signs-a
        u=np.clip((s*r).sum(axis=-1)/den,0.,1.)
        val=np.minimum(val,sq(r-u[...,None]*s))
    return np.sqrt(np.where(inside,0.,val))-radii


def axes(task,q):
    """A fresh model without gates, no collision solver and no stored contacts."""
    e=environment(dict(task=task,flat=True))
    e.reset(seed=2736)
    m,d,idx=e.model,e.data,e.ids
    assert np.all(m.geom_type[idx]==int(mj.mjtGeom.mjGEOM_CAPSULE))
    radii=m.geom_size[idx,0]
    half=m.geom_size[idx,1,None]
    states=np.empty((len(q),len(idx),2,2))
    unit=np.empty((len(idx),3))
    for k,gid in enumerate(idx):
        mj.mju_rotVecQuat(unit[k],np.array([0.,0.,1.]),m.geom_quat[gid])
    for tick,row in enumerate(q):
        d.qpos[:]=row
        mj.mj_kinematics(m,d)
        # Read the parent body's transform directly. No graphics or contact code.
        rotations=d.xmat[m.geom_bodyid[idx]].reshape((-1,3,3))
        pos=d.xpos[m.geom_bodyid[idx]]+np.einsum("bij,bj->bi",rotations,m.geom_pos[idx])
        line=np.einsum("bij,bj->bi",rotations,unit)*half
        assert np.max(abs(pos[:,1])+abs(line[:,1])+radii)<.35
        states[tick,:,0]=(pos-line)[:,[0,2]]
        states[tick,:,1]=(pos+line)[:,[0,2]]
    states[:,:,:,0]-=q[0,0]
    names=[m.geom(int(i)).name for i in idx]
    dt=m.opt.timestep
    e.close()
    return states,radii,names,dt


def verify_flight(gap,dt,row):
    """The flight ends at the last continuous airborne sample, before touchdown.

    A body can dip below the clearance threshold without touching the floor
    and lift again. Do not include that second movement in the peak.
    """
    off,mid,land=row["off"],row["cross"],row["land"]
    assert 0<off<=mid<land<len(gap)
    assert gap[off-1]<.015
    dips=np.flatnonzero(gap[off:land+1]<.015)
    assert len(dips)
    end=off+int(dips[0])-1
    assert mid<=end<land and (land-end)*dt<=.25
    assert abs(row["gap"]-gap[off:end+1].max())<1.e-8
    assert abs(row["flight"]-(end-off)*dt)<1.e-8 and row["flight"]>=.08


def audit(tag,task,q,details):
    p,rad,names,dt=axes(task,q)
    ground=(p[:,:,:,1].min(axis=-1)-rad).min(axis=1)
    rows=[]
    for row in details:
        bar=row["bar"]
        pos,h=row["x"],row["height"]
        d=distance(p,rad,pos,h)
        i,k=np.unravel_index(d.argmin(),d.shape)
        if row.get("jump"):
            assert row["clean"] and row["hit"]<0 and row["stable"]
            assert d[i,k]>=-1.e-8,(tag,bar,d[i,k])
            verify_flight(ground,dt,row)
            assert np.min(p[row["passed"],:,:,0].min(axis=1)-rad)>pos+.055-1.e-8
        rows.append(dict(tape=tag,task=task,bar=bar,h_m=h,verified=int(row.get("jump",False)),
                         closest=names[k],tick=int(i),time_s=i*dt,min_gap_m=float(d[i,k]),
                         adjudicated_hit=int(row["hit"]>=0),overlap=int(d[i,k]<-1e-8)))
    return rows


def examples(folder):
    entries=[]
    first=OUT/"examples"/"first-walk"
    for name in ("up","legvar","tuck"):
        record=json.loads((first/(name+".json")).read_text())
        with np.load(first/(name+".npz")) as z:
            entries.extend(audit(name,"walk",z["qpos"],record["bars"]))
    folder.mkdir(parents=True,exist_ok=False)
    export(folder/"bars.csv",entries)


if __name__=="__main__":
    examples(OUT/"examples"/"geometry")

