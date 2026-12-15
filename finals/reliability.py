"""Assess one locked demonstration walker. No candidate comparison or selection."""
import argparse
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
import numpy as np
import mujoco as mj
from actors import actor
from batch import read,records,dump,write_json
from protocol import ROOT,digest
from results import table
from walk import BASE, FootSensor, environment, trial
from walker_select import verify,ROSTER

DEST=BASE/'reliability'
KEYS=tuple(range(95001,95501))
PREFIX=KEYS[:100]
JOBS=[(k,g) for g in (1,2,4) for k in (KEYS if g==1 else PREFIX)]


def lead_changes(trace,width):
    """Count completed runs of qualifying samples without bridging a boundary."""
    last=streak=lead=changes=0
    for g,r,l in trace:
        code=1 if g>=.1 and r>=.1 and l<.1 else -1 if g<=-.1 and l>=.1 and r<.1 else 0
        streak=(streak+1 if lead==code else 1) if code else 0
        lead=code
        if streak==width:
            changes+=int(last==-code)
            last=code
    return changes


class Guard:
    """Check the decisions from the standard trial path against a parallel simulator."""
    def __init__(self,cfg,gain):
        self.e=environment(cfg)
        self.model=self.e.model
        self.data=self.e.data
        self.shadow=mj.MjData(self.model)
        self.gain=gain
        self.sensor=FootSensor(self.model)
        self.log=[]
        self.path=sha256()

    def __getattr__(self,k):
        return getattr(self.e,k)

    def reset(self,*,seed):
        e,m,g=self.e,self.model,self.gain
        obs,info=e.reset(seed=seed)
        rng=np.random.default_rng(seed)
        p=m.qpos0+rng.uniform(-.005,.005,m.nq)
        v=rng.uniform(-.005,.005,m.nv)
        assert np.array_equal(p,e.data.qpos) and np.array_equal(v,e.data.qvel)
        self.direction=sha256(p.tobytes()+v.tobytes()).hexdigest()
        q=self.shadow
        mj.mj_resetData(m,q)
        q.qpos[:]=m.qpos0+(p-m.qpos0)*g
        q.qvel[:]=v*g
        if g!=1:
            mj.mj_resetData(m,e.data)
            e.data.qpos[:]=q.qpos
            e.data.qvel[:]=q.qvel
            mj.mj_forward(m,e.data)
            e.x0,e.y0=float(q.qpos[0]),float(q.qpos[1])
            e.com0=float(e.data.subtree_com[1,0])
            obs=e.obs()
        assert np.array_equal(q.qpos,e.data.qpos) and np.array_equal(q.qvel,e.data.qvel)
        np.testing.assert_allclose((q.qpos-m.qpos0)/g,p-m.qpos0,rtol=0,atol=3e-16)
        np.testing.assert_allclose(q.qvel/g,v,rtol=0,atol=1.e-17)
        mj.mj_forward(m,q)
        self.start=sha256(q.qpos.tobytes()+q.qvel.tobytes()).hexdigest()
        self.x0=float(q.qpos[0])
        return obs,info

    def step(self,u):
        q=self.shadow
        q.ctrl[:]=u
        for _ in range(4):
            mj.mj_step(self.model,q)
        o,r,end,trunc,info=self.e.step(u)
        assert np.array_equal(q.qpos,self.data.qpos) and np.array_equal(q.qvel,self.data.qvel)
        self.log.append(self.sensor.read(q)[:3])
        fallen=not (.8<q.qpos[1]<2. and abs(q.qpos[2])<1.)
        assert end==(fallen or len(self.log)==2500) and fallen==self.e.fallen
        self.path.update(q.qpos.tobytes()+q.qvel.tobytes()+u.tobytes())
        return o,r,end,trunc,info


def run_job(job):
    key,gain=job
    env=Guard(read(ROSTER/'walker.json')['cfg'],gain)
    result=trial(actor(ROSTER/'walker-2.pt'),{},key,custom_env=env)
    dist=env.shadow.qpos[0]-env.x0
    assert dist==result['metres']
    assert int(len(env.log)==2500 and not env.e.fallen)==result['finish']
    row=dict(key=key,gain=gain,start=env.start,direction=env.direction,trace=env.path.hexdigest(),
             finish=result['finish'],seconds=result['seconds'],metres=dist)
    for w in (1,4,8):
        changes=lead_changes(env.log,w)
        final=lead_changes(env.log[1875:],w)
        strict=int(result['finish'] and dist>=50 and changes>=20 and final>=4)
        if w==1:
            assert (changes,final,strict)==(result['changes'],result['late'],result['goal'])
        if w==4:
            assert changes==result['sustained']
        row.update({f'changes{w}':changes,f'late{w}':final,f'goal{w}':strict})
    assert row['goal1']>=row['goal4']>=row['goal8']
    return row


def summarize(data):
    assert [(int(r['key']),int(r['gain'])) for r in data]==JOBS
    for k in PREFIX:
        rs=[v for v in data if int(v['key'])==k]
        assert len({r['direction'] for r in rs})==1 and len({r['start'] for r in rs})==3
    out=[]
    curves=[]
    for gain,prefix in [(1,False),(1,True),(2,True),(4,True)]:
        cohort=[r for r in data if int(r['gain'])==gain and (not prefix or int(r['key']) in PREFIX)]
        def values(k):
            return np.array([float(r[k]) for r in cohort])
        summary=dict(gain=gain,n=len(cohort),finish=int(values('finish').sum()),
                     metres=values('metres').mean(),median_m=np.median(values('metres')))
        previous=0
        for second in (2,5,10,15,20):
            down=int(sum((values('finish')==0)&(values('seconds')<=second)))
            summary[f'falls_to_{second}']=down-previous
            previous=down
        assert previous==len(cohort)-summary['finish']
        steps=np.rint(values('seconds')/.008).astype(int)
        falls=np.bincount(steps[values('finish')==0],minlength=2501)
        assert falls.sum()==previous and falls[0]==0
        active=len(cohort)-np.cumsum(falls)
        for tick in np.flatnonzero(falls+(np.arange(2501)==0)+(np.arange(2501)==2500)):
            curves.append(dict(n=len(cohort),gain=gain,seconds=.008*tick,standing=active[tick],
                               fraction=active[tick]/len(cohort)))
        for w in (1,4,8):
            summary[f'goal{w}']=int(values(f'goal{w}').sum())
            summary[f'median_changes{w}']=np.median(values(f'changes{w}'))
        print(summary,flush=True)
        out.append(summary)
    table('reliability',out)
    table('survival',curves)


def main(workers):
    choice=verify()
    assert (BASE/"test/results.csv").exists()
    cfg=read(ROSTER/'walker.json')
    assert [cfg['source'],cfg['round']]==choice['chosen']
    assert digest(ROSTER/'walker-2.pt')==cfg['hashes']['walker-2.pt']
    DEST.mkdir(exist_ok=True)
    write_json(DEST/'protocol.json',dict(chosen=choice['chosen'],model=cfg['hashes']['walker-2.pt'],
        plan=digest(ROOT/'design/RELIABILITY.md'),keys=list(KEYS),stress=list(PREFIX)))
    path=DEST/'races.csv'
    if not path.exists():
        with get_context('fork').Pool(workers) as pool:
            data=[]
            for i,r in enumerate(pool.imap(run_job,JOBS,chunksize=4),1):
                data.append(r)
                if i%100==0:
                    print(i,'of',len(JOBS),'starts',flush=True)
        dump(path,data)
    summarize(records(path))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('-j',type=int,default=5)
    main(p.parse_args().j)
