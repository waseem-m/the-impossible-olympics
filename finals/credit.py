"""A separate reward study with fixed-world practice. No change to official scores or racers."""
import argparse
import csv
from hashlib import sha256
import math
from multiprocessing import get_context
import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv

from actors import actor
from arena import Race,H,script
from batch import read,records,dump,write_json,verify_trials,location
from learning import run
from protocol import ROOT,DATA,check,digest,SEEDS,TIMING,starts,courses
from results import table,reduce_rows,avg,profile,unique
from evaluate import require_close

BASE=DATA/"credit"
CASE=40091
CASE_KEY=88401
FRESH=tuple(75217+41*i for i in range(8))
TYPES=('distance','effort','upright')
METRICS=('metres','score','inverted','effort','drag','gain_removed')
PLAN=ROOT/'design/CREDIT_TRIAL.md'


def bank():
    rng=np.random.default_rng([2143704,944000])
    starts=[]
    for i in range(12):
        a=rng.integers(69,89) if i%2 else rng.integers(48,69)
        b=rng.integers(165,185) if i%4>=2 else rng.integers(144,165)
        starts.append((944000+i,int(a),int(b)))
    return starts


def scoring(kind,dx,angle,u):
    if kind=='distance':
        return dx
    if kind=='effort':
        return dx-.005*float(u@u)
    if kind=='upright':
        return min(dx,0.) if math.cos(angle)<0 else dx
    raise ValueError(kind)


class ScoredRace(Race):
    def __init__(self,seed,lane,kind):
        super().__init__('Atlas',seed,lane)
        self.kind=kind
        self.positions=np.empty((H+1,2))

    def step(self,u):
        if self.t==0:
            self.positions[0]=self.data.qpos[0],self.data.qpos[2]
        obs,dx,end,tout,info=super().step(u)
        angle=self.data.qpos[2]
        self.positions[self.t]=self.data.qpos[0],angle
        # VecEnv resets automatically after the horn. Its next reset does not overwrite the trace.
        return obs,scoring(self.kind,dx,angle,u),end,tout,info


def check_scores(x,angle,raw):
    signed=np.diff(x,axis=0)
    inverted=np.cos(angle[1:])<0
    effort=np.square(raw.astype(float).clip(-1.,1.)).sum(-1)
    removed=np.where(inverted,signed.clip(min=0),0.)
    return dict(distance=signed,effort=signed-effort*.005,upright=signed-removed),inverted,effort,removed


def setup(kind,log):
    def monitor(model,buffer,i):
        envs=model.env.envs
        pairs=np.stack([e.positions for e in envs],axis=1)
        base=[e.last[2] for e in envs]
        scores,inv,cost,uncounted=check_scores(pairs[:,:,0],pairs[:,:,1],buffer.actions)
        np.testing.assert_allclose(scores['distance'].sum(0),base,atol=2e-12,rtol=0)
        np.testing.assert_allclose(scores[kind],buffer.rewards,atol=5e-7,rtol=2e-6)
        ret=buffer.rewards.astype(float).sum(0)
        np.testing.assert_allclose(scores[kind].sum(0),ret,atol=2e-5,rtol=2e-6)
        if i==1:
            hashes={k:sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
                 for k,a in (("physical",pairs),("observations",buffer.observations),("raw",buffer.actions))}
            write_json(model.path/'first.json',hashes)
        log.writerow([i,ret.mean(),np.mean(base),scores["upright"].sum(0).mean(),
                     inv.mean()*12.8,cost.sum(0).mean(),uncounted.sum(0).mean()])

    def configure(m):
        assert (m.method,m.camp,m.n_envs,m.gamma,m.config["width"])==("PPO","Atlas",6,1.,.2)
        old=m.env
        m.set_env(DummyVecEnv([lambda i=i:ScoredRace(m.seed,i,kind) for i in range(6)]))
        old.close()
        m.env.seed(m.seed)
        m.config['credit']=kind
        m.credit_monitor=monitor
    return configure


def train_to(folder,seed,kind,budget=1024):
    with (folder.parent/(folder.name+'.csv')).open("x",buffering=1,newline="") as fp:
        log=csv.writer(fp)
        log.writerow(["round","training_return","metres","upright_score","inverted_s","effort","gain_removed"])
        return run(folder,"Atlas",seed,"PPO",.0003,.2,budget,supplement=setup(kind,log))


def folder(seed,kind):
    return BASE/kind/str(seed)


def plan():
    check()
    assert set(FRESH).isdisjoint(sum(SEEDS.values(),[]))
    assert all(k not in {v[0] for tag in TIMING for v in starts(tag)} for k,a,b in bank())
    return dict(method="PPO",camp="Atlas",seeds=FRESH,keys=bank(),post_hoc=CASE,case_start=CASE_KEY,
                settings=TYPES,rounds=1024,rate=.0003,clip=.2,explanation=digest(PLAN))


def train_one(job):
    seed,kind=job
    dest=folder(seed,kind)
    dest.parent.mkdir(parents=True,exist_ok=True)
    if not (dest/'done.json').exists():
        print('Training',seed,kind,flush=True)
        train_to(dest,seed,kind)
    cfg=read(dest/'config.json')
    assert cfg["seed"]==seed and cfg['credit']==kind
    assert read(dest/'done.json')["rounds"]==1024
    assert len(records(dest.parent/(dest.name+'.csv')))==1024
    print('Finished',seed,kind,flush=True)


def audit():
    for s in (CASE,*FRESH):
        paths=[folder(s,k) for k in TYPES]
        assert all(read(p/'first.json')==read(paths[0]/'first.json') for p in paths)
        cfg=[read(p/'config.json') for p in paths]
        assert all(c.pop('credit')==k for c,k in zip(cfg,TYPES))
        assert all(c==cfg[0] for c in cfg)
        if s==CASE:
            archived=location("study",CASE,"Atlas")
            assert read(archived/'config.json')==cfg[0]
            for k in ("final","worlds","poses"):
                assert read(archived/"done.json")[k]==read(paths[0]/"done.json")[k]
    verify_trials("credit",[dict(path=folder(s,k),until=1024) for s in (CASE,*FRESH) for k in TYPES])


def evaluate(job):
    seed,kind=job
    dest=folder(seed,kind)
    path=dest/'evaluation.csv'
    if path.exists():
        return
    policy=actor(dest/'1024.pt')
    e=Race()
    body=[e.model.geom(k).id for k in ('head','torso')]
    rows=[]
    for start,a,b in (bank() if seed!=CASE else [(CASE_KEY,64,160)]):
        for tag,tape in courses(a,b):
            if seed==CASE and tag!='222':
                continue
            obs,_=e.reset(seed=start,options=dict(tape=tape))
            q=np.empty((H+1,2))
            actions=np.empty((H,6))
            q[0]=e.data.qpos[0],e.data.qpos[2]
            drag=0
            reward=0.
            for i in range(H):
                u=policy(obs)
                obs,dx,end,timeout,_=e.step(u)
                q[i+1]=e.data.qpos[0],e.data.qpos[2]
                reward+=scoring(kind,dx,q[i+1,1],u)
                actions[i]=u
                drag+=int(any(g in e.data.contact.geom for g in body))
                assert end==(i==255) and not timeout
            scores,inv,cost,discount=check_scores(q[:,0],q[:,1],actions)
            require_close(scores[kind].sum(),reward,1.e-5)
            require_close(q[-1,0]-q[0,0],e.last[2])
            require_close(scores["upright"].sum()+discount.sum(),e.last[2])
            rows.append(dict(seed=seed,objective=kind,start=start,track=tag,
                group="fixed" if tag[0]==tag[1] else "switch",
                metres=e.last[2],score=scores['upright'].sum(),inverted=inv.sum()*.05,
                effort=cost.sum(),drag=drag*.05,gain_removed=discount.sum(),training_objective=reward))
    e.close()
    dump(path,rows)



def grouped_scores(raw,tracks):
    """Four summaries per reward and seed, with the same key columns in all four."""
    grouped=reduce_rows(raw,['seed','objective','group'],METRICS)
    combined=reduce_rows(grouped,['seed','objective'],METRICS)
    ice=reduce_rows([r for r in tracks if r['track']=='222'],['seed','objective'],METRICS)
    data=grouped+[dict(r,group='overall') for r in combined]+[dict(r,group='ice') for r in ice]
    assert all(r.keys()==grouped[0].keys() for r in data)
    return data


def summarize():
    audit()
    raw=[]
    cases=[]
    for s in (CASE,*FRESH):
        for k in TYPES:
            rows=records(folder(s,k)/'evaluation.csv')
            assert len(rows)==(1 if s==CASE else 120)
            assert all(r["objective"]==k and int(r["seed"])==s for r in rows)
            expected=[(CASE_KEY,'222')] if s==CASE else [(start,tag) for start,a,b in bank()
                                                       for tag,tape in courses(a,b)]
            assert [(int(r['start']),r['track']) for r in rows]==expected
            (cases if s==CASE else raw).extend(rows)
    table('credit_case',cases)
    fr=table('credit_tracks',reduce_rows(raw,['seed','objective','track'],METRICS))
    data=grouped_scores(raw,fr)
    idx=unique(data,"seed","objective","group")
    metrics=list(METRICS)
    for row in data:
        ref=idx[row["seed"],"distance",row["group"]]
        for name in METRICS:
            row["gap_"+name]=row[name]-ref[name]
    metrics+=['gap_'+k for k in METRICS]
    assert len(data)==8*3*4
    table('credit_seed',data)
    result=table('credit_spread',profile(data,['objective','group'],metrics))
    required={r['metric']:r for r in result if (r['objective'],r['group'])==('upright','overall')}
    score=required['gap_score']
    decision=dict(gain=float(score['mean']),positive=int(score['positive']),
        inverted=float(required['gap_inverted']['mean']))
    decision['promising']=bool(decision['gain']>=1. and decision['positive']>=6 and decision['inverted']<=-.25)
    write_json(BASE/'verdict.json',decision)
    print(decision,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('-j',type=int,default=6)
    ap.add_argument('--summarize',action='store_true')
    a=ap.parse_args()
    BASE.mkdir(parents=True,exist_ok=True)
    write_json(BASE/"plan.json",plan())
    if not a.summarize:
        jobs=[(s,k) for s in (CASE,*FRESH) for k in TYPES]
        with get_context("fork").Pool(a.j) as pool:
            list(pool.imap_unordered(train_one,jobs))
            audit()
            list(pool.imap_unordered(evaluate,jobs))
    summarize()

