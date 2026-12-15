"""A memory of recent *physical* supports for reward and observation. No motor assistance."""
import gymnasium as gym
import numpy as np
from walk import Walk, FootSensor, execute, config


class Supports:
    def __init__(self):
        self.last=0
        self.run=0
        self.anchor=0.
        self.count=0

    def update(self,g,rf,lf,x,fallen):
        lead=1 if g>=.15 and rf>=.15 and lf<.1 else -1 if g<=-.15 and lf>=.15 and rf<.1 else 0
        self.run=lead*min(4,abs(self.run)+1) if self.run*lead>0 else lead
        if fallen or abs(self.run)<4 or self.last==lead:
            return 0
        if self.last and x-self.anchor<.25:
            return 0
        paid=int(self.last!=0)
        self.last,self.anchor=lead,x
        self.count+=paid
        return paid

    def observe(self,x):
        return self.last,self.run*.25,max(-2.,min(2.,(x-self.anchor)*4.))


class Stride(Walk):
    def __init__(self,cfg):
        super().__init__(cfg["scaled"],cfg.get("survival",1.))
        self.sensor=FootSensor(self.model)
        self.observation_space=gym.spaces.Box(-np.inf,np.inf,(21,),dtype=np.float32)
        self.cfg=cfg

    def obs(self):
        # Trial.obs allocates using the declared shape. Fill the original 18 slots directly.
        from walk import CENTRE,SCALE
        x=np.empty(21,np.float32)
        x[:8]=self.data.qpos[1:]
        x[8:17]=self.data.qvel.clip(-10,10)
        x[17]=1.-self.t/self.limit
        if self.scaled:
            x[:18]=(x[:18]-CENTRE)/SCALE
        x[18:]=self.support.observe(self.x)
        return x

    def reset(self,*,seed=None,options=None):
        self.support=Supports()
        return super().reset(seed=seed,options=options)

    def step(self,u):
        o,r,end,trunc,_=super().step(u)
        g,rf,lf,_=self.sensor.read(self.data)
        marker=self.support.update(g,rf,lf,self.x,self.fallen)
        o[18:]=self.support.observe(self.x)
        reward=self.cfg["mult"]*(r+marker*self.cfg["bonus"])
        return o,reward,end,trunc,{"accepted":marker}


def scheduled():
    return [(f"step/{s}_{bonus}",config(s,True,.0003,bonus=bonus,mult=.1))
            for s in (63401,63402) for bonus in (0,24,48)]


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('-j',type=int,default=6,help='Concurrent single-thread runs')
    execute(scheduled(),p.parse_args().j)
