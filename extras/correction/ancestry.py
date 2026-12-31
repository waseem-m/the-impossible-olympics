"""Causal reconstruction of the training inputs. No predecessor score is an input."""
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import os, time
import torch
from .inventory import T,S,FX,O,OUT,read,prior_run,resolve,tier_root,valid_source
from .provenance import checksum,check,semantics,digest,TRAIN_END,packet_ok
from .ledger import atomic
from .continuity import Yielded
from tier1.common import safe_write
from finish_line.data import freeze

def beat():
    if os.getenv('V2_HEARTBEAT'):Path(os.environ['V2_HEARTBEAT']).touch()

def tier(action,seed=0,arm='',*,folder=None):
    from tier1 import rivals as v,refinement as f
    from tier1.obstacles import source_actor
    from .contracts import SPRING
    dest=folder or tier_root()
    dest.mkdir(exist_ok=True,parents=True)
    choice=read(T/'calibration/decision.json')['selected']
    check(checksum(source_actor(choice['parent'])),SPRING,'Tier1 source')
    def selected(body):
        if body!='biped':raise ValueError(body)
        return choice
    with ExitStack() as ctx:
        for module in (v,f):
            ctx.enter_context(patch.object(module,'living',lambda b:dest))
            ctx.enter_context(patch.object(module,'selected',selected))
        if action=='bank':
            for split in ('fit','practice'):
                v.obstacle_bank('biped',split)
                v.obstacle_table('biped',split)
                beat()
            return {s:checksum(dest/f'bank/{s}.json') for s in ('fit','practice')}
        if action=='rival':
            path=dest/f'rival-{seed}'
            if path.exists() and not (path/'done.json').exists():
                path.rename(path.with_name(path.name+'-interrupted-'+str(time.time_ns())))
            v.teach('biped',seed,'layout')
            v.Selector(path)
        else:
            path=dest/'motor'/f'{seed}-{arm}'
            os.environ['CORRECTION_RESUME']=digest([semantics(),seed,arm,choice,
                checksum(dest/f'rival-{seed}/done.json') if arm=='adversarial' else None])
            if not (path/'done.json').exists():
                for p in (path/'episodes.csv',path/'progress.json'):
                    if p.exists():p.rename(p.with_suffix('.'+str(time.time_ns())+'.partial'))
            try:f.train('biped',arm,seed)
            except Yielded:return None
            record=read(path/'done.json')
            check(record['decisions'],98304,'motor budget')
            check(record['actor'],checksum(path/'update-48.pt'),'motor')
            check(record['parent'],SPRING,'source')
        return dict(sha=checksum(path/'done.json'),info=read(path/'done.json'))

def prior_spec(book,k):
    r=book['runs'][k]
    check(checksum(Path(r['original'])/'job.json'),r['archive'],'frozen training configuration')
    j=r['job'].copy()
    for role in ('parent','teacher','initial'):
        if j.get(role):j[role]=resolve(book,j[role])
    if j.get('rival'):
        new=tier_root()/Path(j['rival']).name
        j.update(rival=str(new),rival_sha=checksum(new/'policy.pt'))
    if k.startswith(('sd/geometry-','sd/living-')):
        if not j['parent'].get('source_v1') or not j['teacher'].get('source_v1'):
            raise ValueError('old teacher or initial state')
    return j

def run_fit(kind,path,end,pause):
    from hpo import fit
    from fixed_race import coach,interventions
    fn={'wide':fit.fit,'geometry':coach.run,'sd':interventions.fit,'follow':interventions.fit}[kind]
    fn(path,end,TRAIN_END,pause)
    if pause.exists() and not (path/f'policy-{end}.json').exists():return None
    return validate(path,end)

def validate(path,age):
    state=path/f'state-{age}.pt'
    v=read(state.with_suffix('.json'))
    packet_ok(v)
    check(v['sha'],checksum(state),'state')
    check(v['age'],age,'state age')
    policy=read(path/f'policy-{age}.json')
    check(policy['age'],age,'published age')
    check(policy['sha'],checksum(path/f'policy-{age}.pt'),'actor')
    check(policy['commands'],age,'decision ledger')
    return dict(age=age,actor=policy['sha'],state=v['sha'],spec=checksum(path/'job.json'))

def prior(book,k,age,pause):
    r=book['runs'][k]
    path=prior_run(k)
    freeze(path/'job.json',prior_spec(book,k))
    return run_fit(r['kind'],path,age,pause)

def bank(name):
    from overnight import hurdle_access as h,self_starts as s
    src=O/('overnight-'+name)
    inputs=read(src/'registration.json')
    d=prior_run('access/'+name)
    kind=name=='self-starts'
    parent=inputs['parent'] if kind else inputs['jobs'][0]['parent']
    valid_source(parent)
    donors=inputs['donors']
    for r in donors.values():valid_source(r)
    sets={k:dict(approach=[],landing=[]) for k in (('self','borrowed') if kind else ('donor',))}
    spent=0
    for idx,key in enumerate(inputs['bank']):
        actor=donors[h.DONORS[idx//36]]
        if kind:a,b,n,x=s.build((key,parent,actor)); batch=(a,b)
        else:
            a,n,x=h.collect(key,actor,parent['recipe']);batch=(a,)
        spent+=n+x
        for records,states in zip(sets.values(),batch,strict=True):
            for m,q in states.items():records[m].append(q)
        beat()
    sizes={k:{t:len(v) for t,v in records.items()} for k,records in sets.items()}
    assert min(n for counts in sizes.values() for n in counts.values())>=(12 if kind else 8)
    safe_write(d/'bank.pt',lambda f:torch.save(sets,f),replace=True)
    detail=dict(sizes=sizes,spent=spent,donors={k:v['checksum'] for k,v in donors.items()},
                sha=checksum(d/'bank.pt'),semantics=semantics())
    atomic(d/'bank.json',detail)
    return detail

def access(name,index):
    from overnight import hurdle_access as h,academy_access as a
    from .access_identity import binding,config,point,registration
    src=registration(name)
    tag,spec=config(src)[index]
    valid_source(spec['parent'])
    target=prior_run('access/'+name)/tag
    target.mkdir(exist_ok=True,parents=True)
    p=target/f"{spec['seed']}-{spec['arm']}"
    bankdir=prior_run('access/'+('hurdle-access-v4' if name=='academy-access' else name))
    meta=read(bankdir/'bank.json')
    packet_ok(meta)
    check(checksum(bankdir/'bank.pt'),meta['sha'],'rebuilt bank')
    data=torch.load(bankdir/'bank.pt',weights_only=False)[tag]
    bound=binding(name,tag,meta,spec,src['ages'])
    p.mkdir(exist_ok=True)
    freeze(p/'access-source.json',dict(study=name,bank=tag,binding=bound))
    os.environ['CORRECTION_RESUME']=bound
    job=(target,spec,data,TRAIN_END)
    if not (p/'done.json').exists():
        if (p/'updates.json').exists():(p/'updates.json').rename(p/f'partial-{time.time_ns()}.json')
        try:
            if name=='academy-access':a.fit(job)
            else:h.fit(job,ages=tuple(src['ages']))
        except Yielded:return None
    result=read(p/'done.json')
    check(result['age'],src['ages'][-1],'full budget')
    check(result['name'],p.name,'Access training identity')
    points={str(age):point(p,spec,age) for age in src['ages']}
    return dict(result=result,bank=meta['sha'],folder=str(p),points=points,source=checksum(p/'access-source.json'))
