"""Per-study evaluation. Never use a predecessor test set or an old score as an input."""
from contextlib import ExitStack
from collections import Counter
from .access_identity import checkpoint
from .coverage import plan_for, support
from pathlib import Path
from time import monotonic
from unittest.mock import patch
from .ancestry import beat, validate
from .ledger import Board
from .provenance import OUT, semantics, checksum, digest, check
from .inventory import read, valid_source, prior_run, tier_root, T, FX
from .native_plan import prior_panels, access_panels, signature, LIVING, ATTACK, volume
from finish_line.data import freeze, verify, receipt
from tier1.common import save
from fixed_race import sim, lengths

DEST=OUT/'native'
def isolated_tier(arm,seed):
    from tier1 import rivals as rv, refinement, examine
    d=tier_root()
    choice=read(T/'calibration/decision.json')['selected']
    with ExitStack() as s:
        for mod in (rv,refinement):
            s.enter_context(patch.object(mod,'living',lambda b:d))
            s.enter_context(patch.object(mod,'selected',lambda b:choice))
        s.enter_context(patch.dict(rv.LIVING,test=(ATTACK,96)))
        if arm=='layout':
            examine.seal('biped','living')
            if not (d/'challenge.json').exists():examine.layout_test('biped')
            data=read(d/'challenge.json')
            check(data['seal'],checksum(d/'sealed.json'),'rival menu')
            check(data['test'],checksum(d/'bank/test.json'),'new menu')
            return dict(sha=checksum(d/'challenge.json'),episodes=576)
        # Change only the registered start namespace, within this process.
        def keys(*args):
            return range(LIVING,LIVING+96) if args==(6410000,6410096) else range(*args)
        s.enter_context(patch.object(examine,'range',keys,create=True))
        examine.hurdles('biped',arm,seed)
        p=d/'final'/f'{seed}-{arm}.json'
        data=read(p)
        check(data['sealed'],checksum(d/'sealed.json'),'Living lock')
        from tier1.obstacles import PANEL
        check(data['actor'],checksum(examine.resolve('biped',arm,seed)[1]),'Living actor')
        labels=[(k,p) for k in range(LIVING,LIVING+96) for p in PANEL]
        if seed:labels.extend((k,'attacked') for k in range(ATTACK,ATTACK+96))
        check(Counter((r['key'],r['panel']) for r in data['rows']),Counter(labels),'Living starts per actor')
        check({r['key'] for r in data['rows']},set(range(LIVING,LIVING+96)) |
              (set(range(ATTACK,ATTACK+96)) if seed else set()),'fresh Living keys')
        return dict(sha=checksum(p),episodes=len(data['rows']))

def track_entry(v):
    if 'base' in v:
        u=v['base']
        if isinstance(u,str):u=dict(run=u)
        j=read((Path(u['frozen']) if u.get('frozen') else prior_run(u['run']))/'job.json')
        valid_source(j['parent'])
        if 'original' in v:check(j['parent']['checksum'],v['original'],'fixed parent')
        return j['parent']
    from .studies import info
    if 'i' in v:
        r=info(v['i'])
        check(r.get('source_v1',r['checksum']),v['original'],'registered SD participant')
        valid_source(r)
        return r
    path=Path(v['frozen']) if 'frozen' in v else prior_run(v['run'])
    age=v['age'];f=path/f'policy-{age}.pt'
    j=read(path/'job.json')
    if 'frozen' in v:check(checksum(f),v['original'],'frozen v1 actor')
    else:validate(path,age)
    r=dict(j['parent'],weights=str(f),checksum=checksum(f),activation=j['cfg']['activation'],
           residual=j['family']=='switch',parent=j['parent'])
    valid_source(j['parent'])
    return r

def races(g,v):
    from .studies import ROOT
    panel=plan_for(g)
    r=track_entry(v)
    sd=g['mode']=='sd'
    if sd and g['split']=='dev':
        # Cost-free reuse only of exact corrected identity, interface, scenarios and proof.
        f=receipt(ROOT,'dev',g['line']//24,v['i'])
        check(checksum(f),read(f.with_suffix('.proof'))['sha'],'same v2 screen')
        return verify(read(f),r,panel,g['line']//24),r['checksum'],str(f)
    act=sim.load(r);rows=[]
    for j,x in enumerate(panel):
        if not j%16:beat()
        k=x['key'];tier=x['tier'];n=x.get('repeats',1)
        if g['sport']=='running':
            row=sim.run(r,act,k,lengths.running(k,tier,g['easy'],None,None,n),g['line'],g['cap'])
        else:
            bars=lengths.hurdles(k,'biped',tier,g['easy'],None,None,n)
            row=sim.jump(r,act,k,bars,g['cap'],line=g['line'],native_sensors=True)
        rows.append({**row,**x})
    return rows,r['checksum'],None

def panel_eval(g,v):
    mode=g['mode']
    if mode=='reset':
        from overnight import hurdle_access,academy_access
        src=v['source'];a=v['age'];path,sha=checkpoint(g,v)
        args=(src,path) if g['study']=='academy-access' else (path,src)
        score=academy_access.score if g['study']=='academy-access' else hurdle_access.score
        d=score((v['label'],a,*args,g['keys']))
        check(checksum(path),sha,'Access checkpoint during scoring')
        return d['rows'],sha,None
    if mode=='wide':
        from hpo import score
        p=prior_run(v['run']);a=v['age']
        j=read(p/'job.json');sha=validate(p,a)['actor']
        with patch.dict(score.PANEL,{g['split']:list(range(g['first'],g['first']+g['count']//4))}):
            return score.evaluate('wide',j['cfg'],j['parent'],p/f'policy-{a}.pt',g['split']),sha,None
    return races(g,v)

def path_for(k):return DEST/'evaluations'/f'{k}.json'

def evaluate(group,participant,registration):
    g=group;v=participant
    sig=signature(g,v)
    p=path_for(sig)
    if not p.exists():
        start=monotonic()
        rows,actor,reuse=panel_eval(g,v)
        check(len(rows),g['count'],'native panel size')
        save(p,dict(semantics=semantics(),registration=registration,id=sig,
            actor=actor,rows=rows,row_hash=digest(rows),reuse=reuse,
            worker_seconds=monotonic()-start))
    data=read(p)
    if g['mode']=='reset':
        check(data['actor'],checkpoint(g,v)[1],'cached Access actor')
    check((data['id'],data['semantics'],data['row_hash'],data['registration'],len(data['rows'])),
          (sig,semantics(),digest(data['rows']),registration,g['count']),'sealed receipt')
    return dict(sha=checksum(p),cases=len(data['rows']),evaluated=0 if data['reuse'] else len(data['rows']))

def seal(task,groups):
    p=DEST/f'{task}.json'
    freeze(p,dict(semantics=semantics(),design=groups,lineage=checksum(OUT/'lineage.json')))
    registration=checksum(p)
    tasks={}
    for group,g in groups.items():
        basic={k:v for k,v in g.items() if k!='entries'}
        for v in g['entries'].values():
            ticket='native/'+signature(g,v)
            deps=['screen/'+v['i']] if g['mode']=='sd' and g['split']=='dev' else []
            tasks.setdefault(ticket,(dict(group=basic,participant=v,registration=registration),[task,*deps]))
    b=Board()
    with b.transaction():
        for key,(q,deps) in tasks.items():b.add(key,'native',46,q,deps)
        dep=[]
        if task=='legacy-finals':
            b.add('tier-layout','legacy-test',42,dict(arm='layout',seed=0),[task])
            for seed,arm in [(0,'parent')]+[(s,a) for s in (74111,74112,74113) for a in ('ordinary','randomized','adversarial')]:
                key=f'tier-score/{seed}-{arm}'
                b.add(key,'legacy-test',43,dict(arm=arm,seed=seed),['tier-layout'])
                dep.append(key)
        b.add('verified/'+task,'native-end',32,dict(study=task,registration=registration),[*tasks,*dep])
    return dict(sha=registration,profiles=len(tasks),episodes=volume(groups))

def conclude(study,registration):
    from .ledger import keyfile
    from .provenance import LOCAL
    p=DEST/f'{study}.json'
    check(checksum(p),registration,'native seal')
    proof={};rows={}
    b=Board()
    for label,g in read(p)['design'].items():
        beat()
        matched={};summary={};design=plan_for(g)
        check(len(design),g['count'],'registered panel size')
        for i,v in g['entries'].items():
            key=signature(g,v)
            file=path_for(key)
            receipt=keyfile(LOCAL/'receipts','native/'+key,'.json')
            check(checksum(receipt),b.db.execute("select receipt from task where id=?",('native/'+key,)).fetchone()[0],'ledger')
            proof[key]=checksum(file)
            check(proof[key],read(receipt)['result']['sha'],'native packet')
            data=read(file)
            check((data['registration'],data['semantics'],data['id'],data['row_hash']),
                  (registration,semantics(),key,digest(data['rows'])),'native provenance')
            if g['mode']=='wide':
                expected=validate(prior_run(v['run']),v['age'])['actor']
            elif g['mode']=='reset':
                expected=checkpoint(g,v)[1]
            else:
                expected=track_entry(v)['checksum']
            check(data['actor'],expected,'native actor')
            support(data['rows'],design,matched,('biped',g['sport'],g) if 'sport' in g else None)
            times=[r.get('time') for r in data['rows'] if r.get('finish',r.get('legal'))]
            summary[i]=dict(id=key,actor=data['actor'],n=g['count'],finishes=len(times))
        rows[label]=summary
    if study=='legacy-finals':
        for k in ['tier-layout',*['tier-score/'+p.stem for p in (tier_root()/'final').glob('*.json')]]:
            proof[k]=checksum(keyfile(LOCAL/'receipts',k,'.json'))
        check(sum(k.startswith('tier-score/') for k in proof),10,'Living coverage')
    freeze(DEST/(study+'-complete.json'),dict(registration=registration,summaries=rows,checksums=proof))
    return dict(sha=checksum(DEST/(study+'-complete.json')),groups=len(rows))

def run(task,kind,book,q,pause):
    if kind=='legacy-finals':return seal(task,access_panels(book))
    if kind=='earlier':return seal(task,prior_panels(book))
    if kind=='legacy-test':return isolated_tier(**q)
    if kind=='native':return evaluate(**q)
    if kind=='native-end':return conclude(**q)
    raise ValueError(kind)
