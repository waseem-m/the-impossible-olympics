"""Secondary position-based Spring diagnostic and capacity-matched history pilot."""
from collections import deque
from unittest.mock import patch
import time

import gymnasium as gym
import mujoco
import numpy as np
import torch

from athlete_audit.benchmark import reader
from fixed_race import courses,lengths,sim
from fixed_race.adaptive import TRAIN_STOP
from fixed_race.distill_hpo import check_packets
from fixed_race.report import metric,paired
from hpo import fit,design
from tier1.common import read,save,stamp
from tier1.lane import Lane
from .data import FX,SD,freeze,SEEDS,MID
from .research import horizon

LAGS=(1,6,25)
END=MID


def history(obs,previous,enabled):
    x=obs.copy()
    assert len(x)==413 and not x[18:].any()
    if enabled:
        for j,k in enumerate(LAGS):
            if len(previous)>=k:
                x[18+24*j:42+24*j]=previous[-k]
    return x


class Adapt(Lane):
    """One command every four physical substeps. All information available online."""
    def __init__(self,job,lane):
        super().__init__('biped','T6',job['seed'],lane)
        self.job=job
        self.episode=-1
        self.sense=None
        self.observation_space=gym.spaces.Box(-np.inf,np.inf,(413,),np.float32)

    def obs(self):
        if self.sense is None:
            self.sense,_=reader(self.job['parent'],self,20,running=True)
        self.raw=self.sense()
        return history(self.raw,self.previous,self.job['history'])

    def reset(self,**kwargs):
        self.episode+=1
        self.previous=deque(maxlen=25)
        self.actions=[]
        self.sense=None
        self.which=-2
        self.key=2010000000+(self.job['seed']-209100)*1000000+self.lane*100000+self.episode
        self.repeats=1+int(self.lane>=4)
        self.tier='ordinary' if (self.episode+self.lane)%2 else 'hard'
        self.line=self.repeats*50
        self.sections=courses.sections(lengths.running(self.key,self.tier,True,None,None,self.repeats),self.line)
        return super().reset(options=dict(key=self.key,tape=np.zeros(self.n,dtype=np.int8)))

    def step(self,u):
        self.actions.append(u.copy())
        self.previous.append(np.r_[self.raw[:18],u])
        start=self.x
        for _ in range(4):
            index=courses.current(self.sections,self.x)
            if index!=self.which:
                self.which=index
                self.w=0 if index<0 else self.sections[index].law
                level=1. if index<0 else self.sections[index].strength
                self.model.opt.gravity[2]=self.gravity*(level if self.w==1 else 1.)
                self.model.geom_friction[:,0]=self.friction*(level if self.w==2 else 1.)
                self.drive[3,3:]=level if self.w==3 else 1.
            self.data.ctrl[:]=self.drive[self.w]*u
            mujoco.mj_step(self.model,self.data)
            q=self.data.qpos
            fell=not (.8<q[1]<2. and abs(q[2])<1.)
            if fell or self.x>=self.line:
                break
        self.t=min(len(self.actions),self.n)
        end=fell or self.x>=self.line or len(self.actions)>=5000*self.repeats
        return self.obs(),self.x-start,bool(end),False,{}

    def __getstate__(self):
        return self.job,self.lane,self.episode,self.actions

    def __setstate__(self,packet):
        job,lane,episode,actions=packet
        self.__init__(job,lane)
        self.episode=episode-1
        self.reset()
        for u in actions:
            self.step(u)


def masked(r):
    state=dict(fit.checkpoint_actor_source(r))
    k='mlp_extractor.policy_net.0.weight'
    state[k]=state[k].clone()
    state[k][:,18:]=0.
    return state


def spring_fit(path,end):
    from_fn=fit.checkpoint_actor_source
    def neutral(r):
        with patch.object(fit,'checkpoint_actor_source',from_fn):
            return masked(r)
    with patch.object(fit,'make_environment',lambda j,i:fit.Counted(Adapt(j,i))), \
         patch.object(fit,'checkpoint_actor_source',neutral):
        fit.fit(path,end,TRAIN_STOP,path/'pause')


def isolate(p,r,q):
    t=time.monotonic()
    act=sim.load(r)
    sections=lengths.running(q['key'],q['tier'],True,None,None,1)
    a,b=[sim.run(r,act,q['key'],c,50,40) for c in ((),sections[:1])]
    assert a['start']==b['start']==q['start'] and a['physics']==b['physics']==q['physics']
    loss=a['finish'] and not b['finish'] and bool(b['entries']) and b['failure']=='fall'
    save(p,dict(earth=a,first=b,worker_seconds=time.monotonic()-t,loss=loss,full=q))


def trial(p,r,n,enabled):
    t=time.monotonic()
    act=sim.load(r)
    seq=deque(maxlen=25)
    def predict(x):
        u=act(history(x,seq,enabled))
        seq.append(np.r_[x[:18],u])
        return u
    rows=[]
    for j in range(72):
        seq.clear()
        tier='nominal' if j<12 else 'ordinary' if j<48 else 'hard'
        key=1991000000+j
        template=lengths.running(key,tier,True,None,None,n)
        row=sim.run(r,predict,key,template,n*50,n*40)
        rows.append(dict(row,tier=tier))
    save(p,dict(rows=rows,worker_seconds=time.monotonic()-t,checksum=r['checksum']))


def secondary(out,d):
    root=out/'spring'
    r=read(out/'screen.json')['records']['Spring']
    source=SD/'blocks/rung-followup-v1-spring-bridge/1800000'
    assert read(source/'seal-dev-1.json')['checkpoints']['parent']==r['checksum']
    assert read(FX/'fixed-distance-v2/primary/calibration.json')['biped-running']['easy']
    ref=read(source/'dev-1-raw/biped-running/parent.json')['rows']
    jobs=[(root/'isolate'/f'{i}.json',isolate,(root/'isolate'/f'{i}.json',r,q))
          for i,q in enumerate(ref) if q['tier']!='nominal']
    if not d.batch('Spring first section',jobs):
        return
    losses=sum(read(p)['loss'] for p,_,_ in jobs)
    decision=root/'gate.json'
    if not decision.exists():
        save(decision,dict(at=stamp(),losses=losses,n=len(jobs),
             admit=losses>=len(jobs)*.2 and time.time()+horizon(out,END)+5400<TRAIN_STOP))
    if not read(decision)['admit']:
        return
    # Zero dormant actor channels in BOTH arms. The whole current observation
    # remains available and the actor's initial command is unchanged.
    w=masked(r)['mlp_extractor.policy_net.0.weight'].shape[0]
    configs={}
    for s in SEEDS:
        for h in (0,1):
            j=dict(family='wide',method='whole',parent=r,history=h,seed=s,
                   cfg=design.recipe('wide',actor=w,critic=w,lr_mult=.5))
            p=root/f'{s}-{h}'
            freeze(p/'job.json',j)
            configs[p]=j
    if not (root/'parity.json').exists():
        j=next(x for x in configs.values() if x['history'])
        if not d.batch('Spring parity',[(root/'parity.json',proof,(root,j))]):
            return
    if not d.batch('Spring history vs masked',[(p/f'policy-{END}.json',spring_fit,(p,END))
                                               for p in configs],TRAIN_STOP):
        return
    entries={'parent':(r,False)}
    for path,j in configs.items():
        entries[path.name]=(dict(r,weights=str(path/f'policy-{END}.pt'),activation='tanh',
                             checksum=read(path/f'policy-{END}.json')['sha']),j['history'])
    jobs=[]
    for name,(rec,h) in entries.items():
        for n in (1,2):
            p=root/'comparison'/f'{name}-{n}.json'
            jobs.append((p,trial,(p,rec,n,h)))
    if d.batch('Spring paired evaluation',jobs):
        report={}
        for s in SEEDS:
            for n in (1,2):
                a,b,parent=[read(root/'comparison'/f'{k}-{n}.json')['rows']
                            for k in (f'{s}-1',f'{s}-0','parent')]
                for t in ('nominal','ordinary','hard'):
                    x,y,z=([q for q in run if q['tier']==t] for run in (a,b,parent))
                    report[f'{s}-{n}-{t}']=dict(history=metric(x),masked=metric(y),parent=metric(z),
                        paired=paired(x,y),against_parent=paired(x,z))
        freeze(root/'exploratory.json',report)


def verify_race(j,lane=5):
    a=Adapt(j,lane)
    try:
        a.reset()
        r=j['parent']
        act=sim.load(r)
        template=lengths.running(a.key,a.tier,True,None,None,a.repeats)
        race=sim.run(r,act,a.key,template,a.line,40*a.repeats,retain_trace=True)
        while not a.step(act(a.raw))[2]:
            pass
        assert len(a.actions)==race['commands']
        np.testing.assert_array_equal(a.data.qpos,race['qpos'][-1])
        return dict(commands=race['commands'],tier=a.tier,key=a.key,
                    repeats=a.repeats,final_qpos=race['qpos'][-1])
    finally:
        a.close()


def proof(root,j):
    parity=verify_race(j)
    for name,ends in [('whole',[8192]),('split',[4096,8192])]:
        p=root/name
        freeze(p/'job.json',j)
        for end in ends:
            if not (p/f'policy-{end}.json').exists():
                spring_fit(p,end)
    check_packets(root/'whole/state-8192.pt',root/'split/state-8192.pt')
    save(root/'parity.json',dict(at=stamp(),**parity))
