"""Only corrected receipt hashes move a study past a dependency barrier."""
from itertools import product
from .contracts import (ORIGINAL,SEEDS,REFS,FIRST,GRID,START,ARMS,STUDIES,NEW,
                        PRIMARY,RUNS,crit,label,jobs,race_keys,validate_previous)
from .provenance import OUT,check,digest,checksum
from .inventory import read,F,PREVIOUS
from .ledger import Board

def age_id(c,s,a):
    return f'{c}-{s}-{a}'

def initial(b,book):
    b.add('tier/bank','tier',9,dict(action='bank'))
    for s in (74111,74112,74113):
        b.add(f'tier/rival-{s}','tier',12,dict(action='rival',seed=s),['tier/bank'],True)
    for key,row in book['tier'].items():
        s=row['seed'];arm=row['method']
        b.add('tier/'+key,'tier',2 if key=='74112-randomized' else 16,dict(action='motor',arm=arm,seed=s),
              [f'tier/rival-{s}'] if arm=='adversarial' else [],True)
    for k,r in book['runs'].items():
        deps=r['requires']
        for a in r['ages']:
            task=f'prior/{k}/{a}'
            b.add(task,'prior',r['rank'],dict(k=k,age=a),deps,True)
            deps=[task]
    for name,spec in book['access'].items():
        if name!='academy-access':b.add('bank/'+name,'bank',26,dict(name=name))
        for j in range(spec['rows']):
            b.add(f'access/{name}/{j}','access',39,dict(name=name,index=j),
                  ['bank/'+('hurdle-access-v4' if name=='academy-access' else name)],True)
    b.add('parents','parents',2,{},[f'prior/sd/living-randomized/{k}/{s}/{a}' for k,s,a,_,_ in REFS.values()])
    register_grid(b,'Final')
    deps=[f"prior/{k}/{q['ages'][-1]}" for k,q in book['runs'].items() if q['kind']!='follow' or 'prior-policy-kl' in k]
    b.add('roster','roster',6,{},['parents',*deps,*['tier/'+k for k in book['tier']]])
    b.add('earlier','earlier',41,{},['roster']+[f"prior/{k}/{q['ages'][-1]}" for k,q in book['runs'].items()])
    b.add('legacy-finals','legacy-finals',48,{},[f'access/{name}/{j}' for name,spec in book['access'].items()
             for j in range(spec['rows'])]+['tier/'+k for k in book['tier']])

def register_grid(b,stage,extend=()):
    for task,deps,params in jobs(stage,extend):
        c,s,a=params['career'],params['seed'],params['age']
        rank=6 if c.endswith('256') else 7 if c.endswith('128') else 8
        if stage=='Final':rank=5 if params['career'] in [crit(p,64,s)[0] for p in ARMS] else 11
        b.add(task,'fit',rank,params,deps,True)
        b.add('measure/'+age_id(c,s,a),'measure',13,dict(career=c,seed=s,age=a),[task])

def measure_grid(stage,extend=()):
    runs=RUNS+(NEW if stage=='III' else ())
    return ['measure/'+label(*r,a) for r in runs
        for a in (GRID if stage!='I' or (extend and r[0]==extend[0] and r[1] in (64,extend[1])) else FIRST)]

def register_child(b,prior,seal,proof,extend=()):
    # Read and hash the evidence before the short writer transaction. There
    # is deliberately no caller-supplied "verified" flag or digest shortcut.
    from contextlib import nullcontext
    validate_previous(prior,seal,proof)
    if prior=='III':return
    stage=STUDIES[STUDIES.index(prior)+1]
    with nullcontext() if b.db.in_transaction else b.transaction():
        register_grid(b,stage,extend)
        if stage=='I':
            b.add('decide/I','depth',3,{},['complete/Final',*measure_grid('I')])
        else:
            b.add('seal/'+stage,'seal',3,dict(stage=stage),['complete/'+prior,*measure_grid(stage)])

def admit_depth(b,extension):
    register_grid(b,'I-depth',extension)
    b.add('seal/I','seal',3,dict(stage='I'),['decide/I',*measure_grid('I',extension)])

def confirmation(b,stage,seal,sha=None):
    if sha is None:sha=digest(seal)
    deps=[]
    for i in sorted(seal['records']):
        for block in range(3):
            name=f'confirm/{stage}/{i}/{block}'
            b.add(name,'confirm',4,dict(stage=stage,i=i,block=block,seal=sha),['seal/'+stage])
            deps.append(name)
    b.add('complete/'+stage,'complete',2,dict(stage=stage),deps)

def register_archive(b,records):
    deps=[]
    for i in sorted(records):
        task='screen/'+i
        b.add(task,'screen',19,dict(i=i),['roster'])
        deps.append(task)
    b.add('nominate','nominate',9,{},[*deps,*['measure/'+age_id(c,s,a)
                                      for c,s,a in product(ORIGINAL,SEEDS,FIRST)]])

def validate(b,ids):
    deps=[]
    for i in sorted(ids):
        b.add('validate/'+i,'validate',15,dict(i=i),['nominate'])
        deps.append('validate/'+i)
    b.add('final-routing','branch-plan',10,{},['spacing/complete','nominate'])
    b.add('seal/Final','seal',3,dict(stage='Final'),['nominate','final-routing',*deps])
