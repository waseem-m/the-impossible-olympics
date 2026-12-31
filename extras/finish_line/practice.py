"""Paired whole-race PPO. Training changes never change the official judge."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import time

import cloudpickle
import gymnasium as gym
import numpy as np
import torch

from fixed_race import courses,interventions,sim
from fixed_race.adaptive import TRAIN_STOP
from fixed_race.distill_hpo import check_packets
from hpo import design,fit
from tier1.common import read,save,sha,stamp
from tier1.obstacles import Track
from .data import SEEDS, MID, freeze, spacing

STRIDE=4096
EARLY=(MID//4,MID//2,3*MID//4,MID)
AGES=EARLY+(2*MID,4*MID,8*MID)


def terminal(legal,prefix,count,t,limit,speed):
    assert 0<=prefix<=count and (not legal or prefix==count and 0<t<=limit)
    return prefix/count + (1.+speed*(1.-t/limit) if legal else 0.)


def course(key,tier,n,enriched):
    bars=[]
    for j in range(n):
        draw=key+15000000*j
        mod=courses.hurdles(draw,'biped',tier)
        delta=mod[1][0]-13
        if enriched and tier=='hard':
            # Use the same heights, order, start and sign. Sample the two
            # conditional magnitude intervals equally, independently by module.
            rng=np.random.default_rng([933,draw])
            d=rng.uniform(1.,1.25) if rng.random()<.5 else rng.uniform(.25,1.)
            delta=np.copysign(d,delta)
        bars.extend((x+21*j,h) for x,(_,h) in zip((6.,13.+delta,20.),mod))
    return tuple(bars)


class Practice(fit.WholeHurdle):
    def __init__(self,job,lane):
        super().__init__(job,lane,{})
        self.n=1 if job['arm']=='A' or lane<4 else 2
        self.counts=Counter()

    def begin(self):
        self.space=Track('biped',self.spec['parent']['recipe'])
        x=self.space.begin(self.key,self.bars)
        e=self.space.e
        e.line=24*self.n
        e.limit=1500*self.n
        if self.n==2:
            e.trace=np.empty((12001,9))
            e.trace[0]=e.data.qpos
        return x

    def reset(self,*,seed=None,options=None):
        gym.Env.reset(self,seed=seed)
        self.episode+=1
        # Pair reset, tier and height draws by seed, lane and episode, not outcome.
        assert self.episode<100000
        self.key=1920000000+((self.spec['seed']-209100)*8+self.lane)*100000+self.episode
        self.tier='hard' if (self.lane+self.episode)%2 else 'ordinary'
        competent=len(self.recent['whole'])>=8 and np.mean(self.recent['whole'])>=.65
        enriched=self.spec['arm']=='C' or (self.spec['arm']=='D' and competent)
        self.bars=course(self.key,self.tier,self.n,enriched)
        self.active=[]
        self.starts['whole']+=1
        return self.begin(),{}

    def drive(self,u):
        self.space.advance(u)
        track=self.space
        if track.e.t>1500:
            track.sensor.t=1500
            track.o=track.sensor.obs()
        return track.o

    def step(self,u):
        self.commands['whole']+=1
        self.active.append(u.copy())
        x=self.drive(u)
        e=self.space.e
        if not e.stop:
            return x,0.,False,False,{}
        grade=sim.long_verdict(self.space,e.limit,4)
        success=int(grade['legal'])
        self.recent['whole']=(self.recent['whole']+[success])[-12:]
        self.counts[f'{self.tier}-completed']+=1
        self.counts[f'{self.tier}-legal']+=success
        peak=e.trace[:grade['stop']+1,0].max()
        for m in range(self.n):
            at=self.bars[3*m+1][0]
            tail=abs(at-(13+21*m))>1
            tag=f'{self.tier}-module{m+1}-'+('extreme' if tail else 'central')
            self.counts[tag+'-assigned']+=1
            self.counts[tag+'-approached']+=int(peak>=at-1.5)
            self.counts[tag+'-passed']+=int(grade['prefix']>=3*m+2)
        reward=terminal(success,grade['prefix'],len(e.bars),grade['time'],12*self.n,self.spec['bonus'])
        return x,reward,True,False,{}

    def __setstate__(self,d):
        vars(self).update(d)
        if hasattr(self,'active'):
            self.begin()
            for u in self.active:
                self.drive(u)


def spec(parent,seed,arm,bonus=.10,lam=.995,kl=0.):
    source=fit.checkpoint_actor_source(parent)
    width=source['mlp_extractor.policy_net.0.weight'].shape
    assert tuple(width)[1]==413 and parent.get('activation','tanh')=='tanh'
    cfg=design.recipe('wide',actor=width[0],critic=width[0],lr_mult=.5,gamma=1.,lam=lam)
    return dict(family='wide',method='whole',parent=parent,arm=arm,seed=seed,bonus=bonus,
                options=['self-distill'] if kl else [],kl=kl,teacher=parent if kl else None,cfg=cfg)


def environment(job,lane):
    return fit.Counted(Practice(job,lane))


def train(path,end,cutoff=TRAIN_STOP):
    cfg=read(path/'job.json')
    age,src=fit.latest(path)
    if age>end:
        raise RuntimeError('Missing earlier checkpoint in completed career')
    started=time.monotonic()
    with patch.object(interventions,'environment',environment):
        interventions.fit(path,end,cutoff,path/'pause')
    if not (path/f'policy-{end}.json').exists():
        import os
        if time.time()>=cutoff or (os.getenv('V2_PAUSE') and Path(os.environ['V2_PAUSE']).exists()):
            return
        raise RuntimeError('Training stopped before its registered endpoint')
    packet=path/f'state-{end}.pt'
    assert sha(packet)==read(packet.with_suffix('.json'))['sha']
    data=torch.load(packet,map_location='cpu',weights_only=False)
    envs=cloudpickle.loads(data['lanes'])
    counts={}
    for e in envs:
        counts[str(e.env.lane)]=dict(n=e.env.n,steps=e.commands,events=dict(e.env.counts))
    assert sum(c['steps'] for c in counts.values())==end
    from correction.cost import interval
    origin,seconds=interval(path,end)
    save(path/f'cost-{end}.json',dict(at=stamp(),age=end,from_age=origin,seconds=seconds,
         seed=cfg['seed'],lanes=counts,source=str(src),policy_sha=sha(path/f'policy-{end}.pt')))


def preflight(out,r):
    from stable_baselines3.common.buffers import RolloutBuffer
    from types import SimpleNamespace
    for n in (1,2):
        for k in range(3*n+1):
            assert terminal(False,k,3*n,None,12*n,.1)<=1
        assert terminal(True,3*n,3*n,12*n,12*n,.1)==2
        assert terminal(True,3*n,3*n,6*n,12*n,.1)>2
        for i in range(60):
            a=course(1970000000+i,'hard',n,False)
            b=course(1970000000+i,'hard',n,True)
            assert [h for _,h in a]==[h for _,h in b]
            for j in range(n):
                assert (a[3*j+1][0]-13-21*j)*(b[3*j+1][0]-13-21*j)>=0
    # Terminal cut at step 2, collector cut after step 3. No terminal bootstrap.
    buf=SimpleNamespace(buffer_size=3,gamma=1.,gae_lambda=.995,
        values=np.zeros((3,1)),advantages=np.zeros((3,1)),episode_starts=np.array([[1],[0],[1]]),
        rewards=np.array([[0.],[2.],[0.]]))
    RolloutBuffer.compute_returns_and_advantage(buf,torch.tensor([.5]),np.array([0.]))
    np.testing.assert_allclose(buf.returns[:,0],[1.99,2.,.5])
    for arm in ('A','B','C'):
        job=spec(r['Fast'],209110,arm)
        act=sim.load(job['parent'])
        lane=Practice(job,6)
        obs,_=lane.reset()
        trial=sim.jump(job['parent'],act,lane.key,lane.bars,lane.n*12,line=lane.n*24)
        while True:
            obs,reward,term,cut,_=lane.step(act(obs))
            if term:
                break
        assert not cut and trial['commands']==len(lane.active)
        assert reward==terminal(trial['finish'],trial['prefix'],3*lane.n,trial['time'],12*lane.n,.1)
    for arm in ('B','C'):
        job=spec(r['Fast'],209110,arm,kl=.125 if arm=='C' else 0.)
        for run,ends in [('split',(STRIDE,2*STRIDE)),('whole',(2*STRIDE,))]:
            path=out/'preflight'/arm/run
            freeze(path/'job.json',job)
            for end in ends:
                if not (path/f'cost-{end}.json').exists():
                    train(path,end)
        check_packets(*(out/'preflight'/arm/v/f'state-{2*STRIDE}.pt' for v in ('split','whole')))
    save(out/'practice-check.json',dict(at=stamp(),stride=STRIDE,exact=['mixed','extreme-KL'],
                                         terminal=True,bootstrapping=True,judge=True))
