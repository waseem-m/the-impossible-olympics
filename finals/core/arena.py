"""Time-indexed, development-only locomotion environments. A state t precedes action t."""
from functools import lru_cache
import numpy as np
import mujoco as mj
from gymnasium import spaces
from gymnasium.envs.mujoco.half_cheetah_v5 import HalfCheetahEnv

H=256
DEFAULT=(.4,.25,.35)
DEV=771000
def starts():
    return [(DEV+i,48+i*4,184-i*4) for i in range(10)]

def script(u=0,v=0,a=64,b=160):
    w=np.full(H,u,dtype=int)
    w[a:b]=v
    return w

def rng(seed,epoch,kind):
    return np.random.default_rng([91827,seed,epoch,kind])

@lru_cache(maxsize=6)
def schedule(camp,seed,epoch):
    worlds=np.zeros((H,6),np.int8)
    if camp=='Blitz': return worlds
    row=rng(seed,epoch,0).permutation([0,0,0,1,2,3])
    worlds[:]=row
    if camp=='Atlas': return worlds
    assert camp=='Jolt'
    # Precompute fresh permutations. Coin rows with no swaps require no assignment.
    match=rng(seed,epoch,1).permuted(np.tile(np.arange(3),(255,1)),axis=1)
    coins=rng(seed,epoch,2).random((255,3))<2/255
    for t in np.flatnonzero(coins.any(1)):
        e=np.flatnonzero(row==0)[coins[t]]
        x=np.flatnonzero(row!=0)[match[t,coins[t]]]
        row[e],row[x]=row[x],row[e]
        worlds[t+1:]=row
    return worlds

class Race(HalfCheetahEnv):
    def __init__(self,camp='Blitz',seed=0,lane=0,strength=DEFAULT,k=1.,cost=0.):
        super().__init__()
        self.model.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_WARMSTART)
        self.observation_space=spaces.Box(-np.inf,np.inf,(21,),dtype=np.float32)
        self.camp,self.seed_id,self.lane=camp,seed,lane
        self.epoch=-1
        self.k,self.cost=k,cost
        self.base=self.model.geom_friction[:,0].copy()
        self.power=np.array([self.model.actuator(s).id for s in ('bthigh','bshin','bfoot')])
        self.levels=np.ones((4,3))
        self.levels[1:]+=np.diag(np.asarray(strength)-1)
        self.gravity=self.model.opt.gravity[2]
        self.applied=np.zeros(H,dtype=np.int8)
        self.last=None
    def world(self,w):
        self.w=int(w)
        g,f,p=self.levels[self.w]
        self.model.opt.gravity[2]=self.gravity*g
        self.model.geom_friction[:,0]=self.base*f
        self.mult=np.ones(6)
        self.mult[self.power]=p
        self.gauges=self.levels[self.w]-1
    def obs(self):
        o=np.empty(21,np.float32)
        o[:8]=self.data.qpos[1:]
        o[8:17]=self.data.qvel
        o[8:10]/=10
        o[10:17]/=20
        o[17:20]=self.gauges
        o[20]=(H-self.t)/H
        return o
    def reset(self,*,seed=None,options=None):
        if options is None:
            self.epoch+=1
            self.tape=schedule(self.camp,self.seed_id,self.epoch)[:,self.lane]
            seed=int(rng(self.seed_id,self.epoch,10+self.lane).integers(2**32))
        else:
            self.tape=options['tape']
        self.t=0
        self.world(self.tape[0])
        super().reset(seed=seed)
        self.x0=self.data.qpos[0]
        self.start=np.r_[self.data.qpos,self.data.qvel]
        return self.obs(),{}
    def step(self,u):
        x=self.data.qpos[0]
        self.applied[self.t]=self.w
        self.data.ctrl[:]=self.mult*u
        mj.mj_step(self.model,self.data,nstep=5)
        dx=self.data.qpos[0]-x
        self.t+=1
        end=self.t==H
        if end:
            self.last=(self.applied.copy(),self.start,self.data.qpos[0]-self.x0)
        elif self.tape[self.t]!=self.w:
            self.world(self.tape[self.t])
        return self.obs(),float(self.k*(dx-self.cost*np.dot(u,u))),end,False,{}
