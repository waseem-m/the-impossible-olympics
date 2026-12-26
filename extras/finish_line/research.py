"""Outcome-gated matched PPO continuations. No independent outcomes are inputs."""
from pathlib import Path
from statistics import median
import time
import traceback
import json

from fixed_race.adaptive import TRAIN_STOP
from tier1.common import save,read,sha,stamp
from .data import SEEDS, MID, snapshot, receipt, freeze
from .practice import spec, train, EARLY
from .selection import stats, frontier, longitudinal, flags, choose, point


def horizon(out,age,base=0):
    """Use the slower observed quartile for a parallel matched block, plus evaluation."""
    rates=[]
    for p in (out/'training').glob('*/*/progress.json'):
        d=read(p)
        if d['seconds']>20 and d['increment']>0:
            rates.append(d['increment']/d['seconds'])
    rate=sorted(rates)[len(rates)//4] if rates else 1160
    return 1.35*(age-base)/rate+600


def plan_id(parent,arm,bonus=.1,lam=.995,kl=0.):
    return f'{parent}-{arm}-speed{bonus:g}-gae{lam:g}-kl{kl:g}'


def define(parent,arm,**kw):
    return dict(id=plan_id(parent,arm,**kw),parent=parent,arm=arm,**kw)


def member(g,seed,age):
    return f'{g["id"]}-{seed}-{age}'


def path_for(out,g,seed):
    return out/'training'/g['id']/str(seed)


def fit_job(out,roster,g,seed,age):
    p=path_for(out,g,seed)
    cfg=spec(roster[g['parent']],seed,**{k:v for k,v in g.items() if k not in ('id','parent')})
    freeze(p/'job.json',cfg)
    return p/f'cost-{age}.json',train,(p,age)


def collect(out,roster,g,age):
    ids=[]
    for seed in SEEDS:
        p=path_for(out,g,seed)
        rec=snapshot(p/f'policy-{age}.json',g['id']+'-'+str(seed))
        assert read(p/f'cost-{age}.json')['policy_sha']==rec['checksum']
        key=member(g,seed,age)
        roster[key]=dict(rec,experiment=g['id'],base_id=g['parent'],arm=g['arm'])
        ids.append(key)
    return ids


def gate(out,roster,g,ends,archive):
    history=[]
    for age in ends:
        ids=[member(g,seed,age) for seed in SEEDS]
        history.append(longitudinal(out,ids,g['parent']))
    measured=stats(out,'dev',ids)
    front=any(set(ids)&frontier({**archive,**measured},n) for n in (1,2))
    decision=flags(history[-1],history[:-1],front)
    # Include the actual late value-loss evidence before admitting longer GAE traces.
    losses=[]
    for seed in SEEDS:
        log=path_for(out,g,seed)/'updates.jsonl'
        values=[]
        for line in log.read_text().splitlines():
            try:
                row=json.loads(line)
                if row['age']<=ends[-1]:
                    values.append(row['value'])
            except json.JSONDecodeError:
                continue
        if len(values)>=48:
            losses.append(median(values[-24:])>=median(values[-48:-24]))
    decision['credit']=decision['long_gap'] and sum(losses)>=2
    return dict(rule=decision,performance=history[-1])


def schedule_followups(out,roster,arms,decisions,age):
    """Select with development results only. All follow-ups use paired same-age controls."""
    ids=[member(g,s,age) for g in arms for s in SEEDS]
    table=stats(out,'dev',ids+['Fast','Living','Living2','Mix1','Mix2','Mix3'])
    best=next(g for g in arms if g['id']==roster[choose(table,ids)]['experiment'])
    a=best['arm']
    triggers=[d['rule'] for d in decisions.values()]
    # Recovery in any treatment warrants protecting the recovered arm itself.
    slowing=next((g for g in arms if decisions[g['id']]['rule']['speed']),None)
    changes=[]
    if slowing:
        changes.append([slowing,define('Fast',slowing['arm'],bonus=.25),
                        define('Fast',slowing['arm'],bonus=.5)])
    if all(point(table['Living2'][n])[0]>=point(table['Living'][n])[0] for n in (1,2)):
        changes.append([define('Living2',arm) for arm in ('B','C')])
    # The first compatible interpolant to safeguard both hard panels while
    # gaining ordinary finishes on both lengths merits paired refinement.
    eligible=[i for i in ('Mix1','Mix2','Mix3') if all(
        point(table[i][n])[0]>point(table['Living'][n])[0] and
        point(table[i][n],'hard')[0]>=point(table['Living'][n],'hard')[0] and
        point(table[i][n])[1]>=point(table['Living'][n])[1] for n in (1,2))]
    if eligible:
        parent=choose(table,eligible)
        changes.append([define(parent,arm) for arm in ('B','C')])
    if any(t['slow'] for t in triggers):
        g=next(g for g in arms if decisions[g['id']]['rule']['slow'])
        changes.append([g,define('Fast',g['arm'],kl=.125),define('Fast',g['arm'],kl=.5)])
    if (read(out/'route.json')['spacing'] and not any(t['gains']>=2 for t in triggers)
            or max(point(table[i][2],'hard')[0] for i in ids)<point(table['Living'][2],'hard')[0]-.10):
        changes.append([define('Living',arm) for arm in ('B','C')])
    if any(t['credit'] for t in triggers):
        changes.append([best,define('Fast',a,lam=.999)])
    # Concentration before the middle bar or an unsuccessful uniform exposure increase.
    if read(out/'route.json')['spacing'] and not any(t['gains']>=2 for t in triggers):
        changes.append([define('Fast','C'),define('Fast','D')])
    return changes


def run_block(d,roster,archive,tag,arms,cut,simultaneous=()):
    out=d.out
    decisions={}
    ends=[]
    extension_used=False
    for age in (*EARLY,2*MID,4*MID,8*MID):
        folder=out/'gates'/tag
        passed=folder/f'{age}.json'
        admitted=folder/f'admit-{age}.json'
        if not admitted.exists():
            cost=horizon(out,max(age,MID),ends[-1] if ends else 0)
            if time.time()+cost>min(cut,TRAIN_STOP):
                break
            save(admitted,dict(at=stamp(),arms=arms,seeds=SEEDS,age=age,forecast=cost))
        assert read(admitted)['arms']==arms
        jobs=[fit_job(out,roster,g,s,age) for g in arms for s in SEEDS]
        if age==EARLY[0]:
            jobs.extend(simultaneous)
        if not passed.exists():
            d.batch(f'{tag} training {age}',jobs,deadline=TRAIN_STOP)
        if not all(p.exists() for p,_,_ in jobs[:len(arms)*3]):
            break
        ids=[i for g in arms for i in collect(out,roster,g,age)]
        if not passed.exists():
            if not d.batch(f'{tag} development {age}',d.races('dev',roster,ids)):
                break
            decisions={g['id']:gate(out,roster,g,ends+[age],archive) for g in arms}
            reasons=[q['rule'] for q in decisions.values()]
            advance=any(t['advance'] for t in reasons)
            reversal=any(t['reverse'] for t in reasons)
            move=age<MID or (age<8*MID and (advance or (reversal and not extension_used)))
            if age>=4*MID:
                move=move and any(t['improving']>=2 or t['gains']>=2 for t in reasons)
            extension_used|=age>=MID and reversal and not advance
            save(passed,dict(at=stamp(),decisions=decisions,advance=move,used=extension_used))
        result=read(passed)
        decisions=result['decisions']
        extension_used=result['used']
        ends.append(age)
        if not result['advance']:
            break
    return ends,decisions


def investigate(d,roster,archive,cut,extras):
    out=d.out
    route=read(out/'route.json')
    arms=[define('Fast',a) for a in route['arms']]
    ends,decisions=run_block(d,roster,archive,'primary',arms,cut,extras)
    if not ends or max(ends)<MID:
        return []
    age=ends[-1]
    lock=out/'conditional.json'
    if not lock.exists():
        save(lock,dict(at=stamp(),based_on=age,blocks=schedule_followups(out,roster,arms,decisions,age)))
    for j,group in enumerate(read(lock)['blocks']):
        try:
            run_block(d,roster,archive,f'follow-{j}',group,cut)
        except Exception:
            save(out/f'follow-error-{j}.json',dict(at=stamp(),trace=traceback.format_exc()),replace=True)
            print(traceback.format_exc(),flush=True)
    return [member(g,s,age) for g in arms for s in SEEDS]
