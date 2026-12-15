"""Conservative capsule separation under linear interpolation of joint coordinates.

This secondary engineering check never participates in scoring or control.
"""
from __future__ import annotations
from functools import lru_cache
import numpy as np
import mujoco as mj

from geometry import distance
from practice import environment

EPS=1e-8
MAX_DEPTH=16
BUDGET=8192


class Chain:
    def __init__(self,task):
        e=environment(dict(task=task,flat=True))
        e.reset(seed=2736)
        m,d,idx=e.model,e.data,e.ids
        self.model=m
        self.data=d
        self.idx=idx
        self.radii=m.geom_size[idx,0]
        self.bodies=m.geom_bodyid[idx]
        assert (m.nq,m.njnt)==(9,9)
        assert np.array_equal(m.jnt_qposadr,np.arange(9))
        assert np.all(m.jnt_type[:2]==mj.mjtJoint.mjJNT_SLIDE)
        assert np.all(m.jnt_type[2:]==mj.mjtJoint.mjJNT_HINGE)
        assert len(set(m.jnt_bodyid[:3]))==1
        assert len(set(m.jnt_bodyid[2:]))==7
        assert np.allclose(m.jnt_axis[:2],[[1,0,0],[0,0,1]],rtol=0,atol=1e-13)
        assert np.allclose(np.abs(m.jnt_axis[2:]),[[0,1,0]],rtol=0,atol=1e-13)
        assert np.all(m.geom_type[idx]==mj.mjtGeom.mjGEOM_CAPSULE)
        self.axes=np.empty((len(idx),3))
        for k,gid in enumerate(idx):
            mj.mju_rotVecQuat(self.axes[k],np.array([0.,0.,1.]),m.geom_quat[gid])
        self.axes*=m.geom_size[idx,1,None]
        side=self.transforms(m.qpos0)
        lookup={int(body):j for j,body in enumerate(m.jnt_bodyid) if j>=2}
        self.arms=np.zeros((7,len(idx)))
        norm=np.linalg.norm
        for i,start in enumerate(self.bodies):
            body=int(start)
            last=None
            track=0.
            while body:
                hinge=lookup[body]
                pivot=d.xanchor[hinge].copy()
                if last is None:
                    track=max(norm(side[i,0]-pivot),norm(side[i,1]-pivot))
                else:
                    track+=norm(pivot-last)
                self.arms[hinge-2,i]=track
                last=pivot
                body=int(m.body_parentid[body])
            assert self.arms[0,i]>0
        # Keep the compiled kinematic model and private buffers only.
        e.close()

    def transforms(self,q):
        m,d=self.model,self.data
        d.qpos[:]=q
        mj.mj_kinematics(m,d)
        mat=d.xmat[self.bodies].reshape((-1,3,3))
        point=d.xpos[self.bodies]+np.einsum("bik,bk->bi",mat,m.geom_pos[self.idx])
        offset=np.einsum("bik,bk->bi",mat,self.axes)
        assert np.max(abs(point[:,1])+abs(offset[:,1])+self.radii)<.35
        return np.stack((point-offset,point+offset),axis=1)

    def pose(self,q,x0):
        p=self.transforms(q)[:,:,[0,2]]
        p[...,0]-=x0
        return p

    def limits(self,dq):
        return np.linalg.norm(dq[...,:2],axis=-1,keepdims=True)+np.abs(dq[...,2:])@self.arms


@lru_cache(maxsize=2)
def chain(task):
    return Chain(task)


def bound(left,right,speed):
    if np.any(np.abs(left-right)>speed+1e-10):
        raise AssertionError("Inconsistent distance or motion bound")
    return .5*(left+right-speed)


def divide(samples,limits,midpoint,*,max_depth=MAX_DEPTH,budget=BUDGET):
    """Check a time by capsule array. 'midpoint' evaluates fractional ticks."""
    lows=bound(samples[:-1],samples[1:],limits).min(axis=1)
    upper=float(np.min(samples))
    at=float(np.argmin(samples.min(axis=1)))
    active=np.flatnonzero(lows<=EPS)
    lower=float(np.min(lows,where=lows>EPS,initial=np.inf))
    count=depth=0
    uncertain=False
    pending=[(float(i),1.,samples[i],samples[i+1],limits[i],0,float(lows[i])) for i in active]
    while pending:
        t,span,a,b,L,d,lo=pending.pop()
        if upper< -EPS or count>=budget or d>=max_depth:
            lower=min(lower,lo)
            uncertain=True
            continue
        mid=t+span*.5
        z=midpoint(mid)
        val=float(z.min())
        count+=1
        if val<upper:
            upper=val
            at=mid
        depth=max(depth,d+1)
        for start,left,right in ((t,a,z),(mid,z,b)):
            half=L*.5
            margin=float(bound(left,right,half).min())
            if margin>EPS:
                lower=min(lower,margin)
            else:
                pending.append((start,span*.5,left,right,half,d+1,margin))
    status="overlap" if upper< -EPS else "unresolved" if uncertain else "separated"
    assert np.isfinite(lower) and lower<=upper+1e-9
    assert (lower>EPS)==(status=="separated")
    return dict(interpolation=status,lower_mm=lower*1000,sampled_mm=upper*1000,closest_tick=at,
                suspect_intervals=len(active),extra_poses=count,max_depth=depth)


def sweep(task,q,where,height,d):
    rig=chain(task)
    assert d.shape==(len(q),len(rig.idx))
    L=rig.limits(np.diff(q,axis=0))

    def substep(tick):
        i=int(tick)
        z=tick-i
        sample=q[i]*(1-z)+q[i+1]*z
        pose=rig.pose(sample,q[0,0])
        return distance(pose,rig.radii,where,height)

    return divide(d,L,substep)

