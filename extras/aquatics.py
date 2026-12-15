"""Two joint motors in the original planar fluid. Evaluate whole-body travel."""
import math
import gymnasium as gym
import numpy as np
from pilots import Trial, reset_key


class Pool(gym.Env):
    def __init__(self,cfg,seconds=20):
        self.cfg=cfg
        self.body=Trial('swimmer',root_objective=cfg.get('root',False))
        self.dt=self.body.dt
        self.limit=self.body.limit=round(seconds/self.dt)
        self.model=self.body.model
        self.data=self.body.data
        self.action_space=self.body.action_space
        self.inputs=cfg.get("inputs","base")
        n={"base":9,"scale":9,"angles":10,"lane":11}[self.inputs]
        self.observation_space=gym.spaces.Box(-np.inf,np.inf,(n,),dtype=np.float32)
        self.penalty=cfg.get('drift',0.)
        self.factor=cfg.get('factor',1.)

    @property
    def x(self):
        return self.body.com

    @property
    def t(self):
        return self.body.t

    @property
    def root(self):
        return float(self.data.qpos[0]-self.body.x0)

    @property
    def lateral(self):
        return float(self.data.subtree_com[1,1]-self.y0)

    def encode(self,x):
        if self.inputs=="base":
            return x
        # Constant physical scales, no stateful observation transformations.
        x[3:8]*=(2.,2.,.5,.25,.25)
        if self.inputs=="scale":
            return x
        h=self.data.qpos[2]
        values=np.empty(self.observation_space.shape,np.float32)
        values[0:2]=math.sin(h),math.cos(h)
        values[2:10]=x[1:]
        if self.inputs=="lane":
            values[-1]=self.lateral
        return values

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        key=int(self.np_random.integers(10000000,90000000)) if options is None else options["key"]
        self.key=key
        self.fallen=False
        o,_=self.body.reset(seed=reset_key("swimmer",key))
        self.y0=float(self.data.subtree_com[1,1])
        self.x0=self.body.com0
        return self.encode(o),{}

    def step(self,u):
        o,r,done,_,_=self.body.step(u)
        if self.penalty:
            r-=self.penalty*self.lateral**2
        return self.encode(o),r*self.factor,done,False,{}

