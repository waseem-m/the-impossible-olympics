"""Recompute the registered Final routing using development only. Never gate a mandatory career."""
from itertools import product
import time
from .contracts import ORIGINAL, FIRST, BASE, SEEDS
from .provenance import TRAIN_END, CLOSE, LOCAL, check, checksum,digest
from .ledger import Board, allowed
from .studies import ROOT,info,put,freeze,score,beat,read,ancestry
from finish_line import data,screen,research as research,selection,practice
from tier1.common import save
from fixed_race import sim

def gaps(b,block,task):
    jobs=[]
    for i,j in product(data.DIA,range(0,24,6)):
        name=f'spacing/{block}/{i}/{j}'
        b.add(name,'branch-gap',18,dict(i=i,j=j,block=block),[task])
        jobs.append(name)
    b.add(f'spacing/route-{block}','branch-route',11,dict(block=block),jobs)

def gap(i,j,block):
    proof={}
    r=info(i)
    for k,n in product(range(j,j+6),(1,2)):
        split=f'gap{block}-{k}'
        path=data.receipt(ROOT,split,n,i)
        if not path.exists():data.evaluate(ROOT,split,n,i,r)
        data.verify(read(path),r,list(data.spacing(block,n,k)),n)
        freeze(path.with_suffix('.proof'),dict(sha=checksum(path)))
        proof[str(path.relative_to(ROOT))]=checksum(path)
        beat()
    return proof

def advance(arms,ages,used,table):
    rules={g['id']:research.gate(ROOT,{},g,ages,table) for g in arms}
    rs=[v['rule'] for v in rules.values()]
    up=any(t['advance'] for t in rs)
    reverse=any(t['reverse'] for t in rs)
    age=ages[-1]
    go=age<BASE or (age<FIRST[-1] and (up or (reverse and not used)))
    if age>=4*BASE:go=go and any(t['improving']>=2 or t['gains']>=2 for t in rs)
    return dict(decisions=rules,advance=go,used=used or (age>=BASE and reverse and not up))

def alternatives():
    # Fixed mandatory route regardless of corrected decisions. Register additional
    # arms separately, then start only after every mandatory block is verified.
    route=read(ROOT/'route.json')
    active=[research.define('Fast',arm) for arm in route['arms']]
    if not all(g['id'] in ORIGINAL for g in active):
        return [active]
    archive=selection.stats(ROOT,'dev',read(ROOT/'archive.json'))
    used=False
    for j,age in enumerate(FIRST):
        d=advance(active,FIRST[:j+1],used,archive)
        freeze(ROOT/'routing'/f'{age}.json',d)
        used=d['used']
        if not d['advance']:break
    roster={research.member(g,s,age):info(research.member(g,s,age)) for g in active for s in SEEDS}
    groups=research.schedule_followups(ROOT,roster,active,d['decisions'],age)
    return [block for block in groups if any(g['id'] not in ORIGINAL for g in block)]

def can_fit(age,previous,lanes):
    import shutil
    a=read(LOCAL/'grant.json')
    if not a['healthy'] or time.time()-a['at']>120:return False
    # Protect the final review window if the original blocks needed the contingency day.
    if (LOCAL/'contingency-2.json').exists() and not (ROOT.parent/'reports/verification.json').exists():return False
    if not allowed(shutil.disk_usage('/mnt/shared').free,shutil.disk_usage(LOCAL).free,
                   a['usage']['projected'],8,(0,2<<30)):return False
    slots=max(1,21-a['critic_requested']-a['visual'])
    cost=research.horizon(ROOT,age,previous)*max(1,(lanes+slots-1)//slots)
    return time.time()+cost<min(TRAIN_END,CLOSE-3600)

def next_block(task,number,j=0,used=False):
    agenda=read(ROOT/'additional.json')
    if number>=len(agenda):
        freeze(ROOT/'conditional-close.json',dict(blocks=len(agenda)))
        return dict(completed=len(agenda))
    group=agenda[number];a=FIRST[j]
    pilots=[g for g in group if g['id'] not in ORIGINAL]
    prev=FIRST[j-1] if j else 0
    if not can_fit(max(a,BASE),prev,3*len(pilots)):
        freeze(ROOT/'conditional-deferred.json',dict(block=number,age=a,reason='operational window or reserves'))
        return dict(deferred=True,at=a)
    b=Board()
    with b.transaction():
        jobs=[]
        for g,s in product(pilots,SEEDS):
            name='extra/'+research.member(g,s,a)
            if not b.db.execute('SELECT 1 FROM task WHERE id=?',(name,)).fetchone():
                b.add(name,'branch-fit',61,dict(g=g,s=s,a=a),[task],True)
            jobs.append(name)
        b.add(f'extra-gate/{number}/{a}','branch-advance',59,dict(number=number,j=j,used=used),jobs)
    return dict(budget=a,block=number)

def additional_fit(g,s,a):
    p=research.path_for(ROOT,g,s)
    job=practice.spec(info(g['parent']),s,**{k:v for k,v in g.items() if k not in ('id','parent')})
    freeze(p/'job.json',job)
    if not (p/f'cost-{a}.json').exists():practice.train(p,a,TRAIN_END)
    if not (p/f'cost-{a}.json').exists():return
    result=ancestry.validate(p,a)
    name=research.member(g,s,a)
    put(name,dict(data.snapshot(p/f'policy-{a}.json',g['id']+'-'+str(s)),experiment=g['id'],
                  base_id=g['parent'],arm=g['arm'],supplementary=True))
    for t,n in product(('dev','validation'),(1,2)):score(name,t,n)
    return result

def advance_extra(task,number,j,used):
    group=read(ROOT/'additional.json')[number]
    d=advance(group,FIRST[:j+1],used,selection.stats(ROOT,'dev',read(ROOT/'archive.json')))
    path=ROOT/'optional'/str(number)
    freeze(path/'gates'/f'{j}.json',d)
    if d['advance']:return next_block(task,number,j+1,d['used'])
    # Only a completed, equally exposed block can enter fresh assessment.
    ids={research.member(g,s,FIRST[j]) for g in group for s in SEEDS}|{g['parent'] for g in group}
    lock=dict(age=FIRST[j],arms=group,records={i:info(i) for i in ids},status='supplementary, separate from mandatory studies',
              keys=[list(range(2131800000+10000*number+1000*b,2131800176+10000*number+1000*b)) for b in range(3)])
    freeze(path/'lock.json',lock)
    b=Board()
    with b.transaction():
        jobs=[]
        for i in sorted(ids):
            name=f'extra-fresh/{number}/{i}'
            b.add(name,'branch-confirm',58,dict(number=number,i=i,seal=digest(lock)),[task])
            jobs.append(name)
        b.add(f'extra-end/{number}','branch-end',58,dict(number=number),jobs)
    return dict(seal=digest(lock),entries=len(ids))

def confirm_extra(number,i,seal):
    path=ROOT/'optional'/str(number)
    lock=read(path/'lock.json')
    check(digest(lock),seal,'supplementary roster')
    record=info(i)
    check(lock['records'][i],record,'supplementary identity')
    act=sim.load(record)
    hashes={}
    for b,n in product(range(3),(1,2)):
        rows=[];f=path/f'{i}-{b}-{n}.json'
        cases=[dict(q,key=k) for q,k in zip(data.panel('validation',n),lock['keys'][b],strict=True)]
        if not f.exists():
            for q in cases:
                z=sim.jump(record,act,q['key'],data.layout(q),12*n,line=24*n,native_sensors=True)
                rows.append({**z,**q})
            save(f,dict(adapter=data.VERSION,semantics=data.semantics(),identity=data.identity(record),
                       checkpoint=record['checksum'],panel=digest(cases),row_hash=digest(rows),lock=seal,rows=rows))
        d=read(f)
        check(d['lock'],seal,'optional study')
        data.verify(d,record,cases,n)
        hashes[f.name]=checksum(f)
        beat()
    return hashes

def finish_extra(task,number):
    from finish_line.confirm import comparison
    path=ROOT/'optional'/str(number);lock=read(path/'lock.json')
    summaries={}
    for n in (1,2):
        runs={i:[r for b in range(3) for r in read(path/f'{i}-{b}-{n}.json')['rows']] for i in lock['records']}
        for s in SEEDS:
            ref=research.member(lock['arms'][0],s,lock['age'])
            for g in lock['arms']:
                i=research.member(g,s,lock['age'])
                summaries[f'{i}/{n}']={k:comparison(runs[i],runs[k]) for k in (ref,g['parent'])}
    freeze(path/'exploratory-descriptive-only.json',summaries)
    return next_block(task,number+1)

def run(task,kind,q):
    if kind=='branch-gap':return gap(**q)
    if kind=='branch-route':
        block=q['block']
        result=screen.effects(ROOT,block+1)
        freeze(ROOT/f'spacing-{block}.json',result)
        b=Board()
        with b.transaction():
            if result['arms']:
                freeze(ROOT/'route.json',result)
                b.add('spacing/complete','branch-ready',12,{},[task])
            else:gaps(b,1,task)
        return result
    if kind=='branch-ready':return read(ROOT/'route.json')
    if kind=='branch-plan':
        plan=alternatives()
        freeze(ROOT/'additional.json',plan)
        return dict(arms=plan,source='development only')
    if kind=='branch-start':return next_block(task,0)
    if kind=='branch-fit':return additional_fit(**q)
    if kind=='branch-advance':return advance_extra(task,**q)
    if kind=='branch-confirm':return confirm_extra(**q)
    if kind=='branch-end':return finish_extra(task,**q)
    raise ValueError(kind)
