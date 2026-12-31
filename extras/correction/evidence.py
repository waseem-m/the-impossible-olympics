"""Independent admission and handoff checks. Never infer a roster from its length."""
from itertools import product
from functools import partial
from . import contracts as c
from .inventory import read, valid_source, PREVIOUS
from .provenance import check,checksum
from .ledger import keyfile
from fixed_race.report import metric
from finish_line import data,selection
from critic_study import core

def attached(earlier,latest):
    expected={f'{p}-{w}-{s}' for p,w,s in c.RUNS}
    check(set(earlier),expected,'II registered careers')
    for k in expected:check(latest[k],earlier[k],'inherited II choice '+k)

def ownership(stage,plan):
    """Derive the complete candidate IDs independently of the selected IDs."""
    if stage=='Final':
        careers={f'{arm}/{seed}':(arm.split('-')[0],{f'{arm}-{seed}-{a}' for a in c.FIRST})
                 for arm,seed in product(c.ORIGINAL,c.SEEDS)}
    else:
        grid=c.FIRST if stage=='I' else c.GRID
        careers={f'{p}-{w}-{s}':(p,{c.label(p,w,s,a) for a in grid})
                 for p,w,s in c.RUNS+(c.NEW if stage=='III' else ())}
    check(set(plan['choices']),set(careers),'career coverage')
    for k,(parent,ids) in careers.items():
        q=plan['choices'][k]
        check(q['candidates'],len(ids),'candidate opportunities')
        if q['registered'] not in ids or not set(q['passed'])<=ids:
            raise ValueError('wrong seed or configuration '+k)
        check(q['eligible'],bool(q['passed']),'eligible set')
        check(q['qualified'],q['registered'] if q['eligible'] else parent,'same-seed selection')
        check(q['fallback'],None if q['eligible'] else parent,'registered fallback')

def reselect(stage,plan,extension):
    from . import studies as s
    if stage=='Final':
        expected=s.qualified_final()[0]
    else:
        ids=[c.label(*run,a) for run in c.RUNS+(c.NEW if stage=='III' else ())
             for a in (c.FIRST if stage=='I' else c.GRID)]+list(c.ARMS)
        scores=selection.stats(s.ROOT,'validation',ids)
        check(set(scores),set(ids),'validation coverage')
        expected=c.width_selection(stage,scores,s.ROOT,extension)
    check(plan,expected,'recomputed selection including tie order')

def design(stage,lock,plan,extension):
    roles=set(lock['records'])
    check(lock['study'],stage,'stage')
    check(lock['keys'],[c.race_keys(stage,b) for b in range(3)],'disjoint panel')
    check(lock['identities'],{i:data.identity(v) for i,v in lock['records'].items()},'identity mapping')
    check(len(set(lock['identities'].values())),len(roles),'one evaluation per policy')
    ownership(stage,plan)
    need={c.MIX_B,'Living','Mix2','Fast','Living2','Geometry','Wide',*lock['references']}
    allowed=set(lock['allowed'])
    if stage=='Final':
        check(set(plan['choices']),{f'{g}/{s}' for g,s in product(c.ORIGINAL,c.SEEDS)},'Final arms')
        for field,col in [('qualified_primary','qualified'),('primary','registered')]:
            role=plan['principal'][col]
            check(lock[field],lock.get('aliases',{}).get(role,role),'selected identity')
        check(lock['methods'],sorted(f'Fast-{a}-speed0.1-gae0.995-kl0-{s}-{c.START}'
                                      for a,s in product('BC',c.SEEDS)),'paired Fast controls')
        aliases=lock.get('aliases',{})
        check(set(aliases)&roles,set(),'alias cannot occupy a second role')
        check(set(aliases.values())-roles,set(),'alias target')
        check(allowed,{aliases.get(i,i) for i in plan['allowed']},'Final permissions')
        if not plan['principal']['eligible']:
            check(lock['qualified_primary'],'Living','principal fallback')
            check(allowed,set(),'no eligible challenger')
        need.update(plan['original']['names'])
        need.update(lock['methods'])
        check(set(lock['names']),roles,'Final names')
        for i,r in lock['records'].items():
            if r.get('registered_parent'):need.add(r['registered_parent'])
            if r.get('base_id'):need.add(r['base_id'])
            if 'ancestry' in r:
                link=r['ancestry']
                check(lock['identities'][link['role']],link['identity'],'archived parent identity')
                check(r['registered_parent'],link['role'],'parent role')
    else:
        check(lock['primary'],c.PRIMARY[stage],'principal contrast')
        for key,choice in plan['deployment'].items():
            qualified={x['qualified'] for k,x in plan['choices'].items() if k.rsplit('-',1)[0]==key and x['eligible']}
            if choice not in (qualified or {None}):raise ValueError('unqualified width deployment')
        runs=c.RUNS+(c.NEW if stage=='III' else ())
        check(set(plan['choices']),{f'{p}-{w}-{s}' for p,w,s in runs},'critic careers')
        check(allowed,{i for i in plan['deployment'].values() if i},'eligible deployments')
        for item in ('nominees','deployment','methods'):check(lock[item],plan[item],item)
        expected={}
        for p,w,s in runs:
            need.add(c.label(p,w,s,c.START))
            if stage!='I':expected[c.label(p,w,s,c.END)]=c.label(p,w,s,c.START)
        check(lock['endpoints'],expected,'matched start/end')
        needed={}
        for p,w in sorted({(p,w) for p,w,s in runs}):
            for ref in ([64,128] if stage=='III' else [64]):
                if ref>=w:continue
                ages={'fixed':c.START if stage=='I' else c.END,'selected':None,'selected-eligible':None}
                if stage!='I':ages['start']=c.START
                elif extension==[p,w]:ages['deep']=c.END
                for mode,age in ages.items():
                    name=f'{p}-{w}-'+(f'v{ref}-' if stage=='III' else '')+mode
                    def choose(v,s):
                        return c.label(p,v,s,age) if age else plan['choices'][f'{p}-{v}-{s}'][
                            'qualified' if mode.endswith('eligible') else 'registered']
                    needed[name]=[dict(seed=s,parent=p,treatment=choose(w,s),control=choose(ref,s)) for s in c.SEEDS]
        check(lock['methods'],needed,'full paired design')
        for rows in needed.values():
            for row in rows:need.update(row[k] for k in ('treatment','control','parent'))
    for k,q in plan['choices'].items():
        p=k.split('-')[0]
        need.update((q['registered'],q['qualified']))
        check(q['eligible'],q['registered'] in q['passed'],'validation decision')
        if not q['eligible']:check(q['qualified'],p,'same-career fallback')
    if stage=='Final':
        check(set(aliases)-need,set(),'unregistered alias')
        need={aliases.get(i,i) for i in need}
    check((need|allowed)-roles,set(),'mandatory actors and controls')
    check(set(lock['historical_comparators'])-roles,set(),'aliases')
    aliases=[a for vals in lock['historical_comparators'].values() for a in vals]
    check(len(set(aliases)),len(aliases),'one mapping per historical name')
    if not aliases:raise ValueError('missing historical references')

def validation(stage):
    from . import studies as s
    grid=c.FIRST if stage=='I' else c.GRID
    if stage=='Final':ids=read(s.ROOT/'validation.json')
    else:ids=[c.label(*r,a) for r in c.RUNS+(c.NEW if stage=='III' else ()) for a in grid]+list(c.ARMS)
    hashes={}
    for i in sorted(ids):
        for n in (1,2):
            core.verify_rows(s.ROOT,'validation',n,i,s.info(i))
            hashes[f'{i}/{n}']=checksum(data.receipt(s.ROOT,'validation',n,i))
    return hashes

def decision(stage,path,prior,observed):
    # Do not merge a free-form mapping over verified lineage fields.
    from hashlib import sha256
    import json
    raw=path.read_bytes()
    d=json.loads(raw)
    check(d,observed,'unchanged development decision')
    if d['source'] not in ('dev','dev-fixture') or {'predecessor','source_tag'} & d.keys():
        raise ValueError('unrecognized decision metadata')
    extra=dict(extend=d['extend'],predecessor=prior,source=sha256(raw).hexdigest())
    if stage=='I':
        extra.update({k:v for k,v in d.items() if k not in ('source','extend')})
        extra['source_tag']=d['source']
    return extra

def structure(stage,lock):
    from . import studies as s
    out=s.work(stage)
    plan=read(out/'selection.json')
    ext=read(out/'extension.json')
    check(lock['inputs'],checksum(out/'selection-inputs.json'),'sealed validation manifest')
    protocol=read(out/'protocol.json')
    check(protocol['registration'],checksum(s.OUT/'protocol.json'),'registration')
    check(protocol['stage'],stage,'protocol stage')
    check(protocol['primary'],c.PRIMARY[stage],'principal comparison')
    if stage!='Final':
        prev=c.STUDIES[c.STUDIES.index(stage)-1]
        base=s.work(prev)
        check(protocol['prior'],checksum(base/'complete.json'),'predecessor')
        check(ext['predecessor'],protocol['prior'],'previous decision')
        check(ext['source'],checksum(s.ROOT/'extension.json'),'I decision')
        path=s.ROOT/'extension.json'
        check(ext,decision(stage,path,protocol['prior'],read(path)),'extension metadata')
        old=read(base/'confirmation-lock.json')
        check(set(old['records'])-set(lock['references']),set(),'carry prior controls')
        for i,key in old['identities'].items():check(lock['identities'][i],key,'inherited actor')
        if stage=='III':attached(read(base/'selection.json')['choices'],plan['choices'])
    design(stage,lock,plan,ext.get('extend',[]))
    check(validation(stage),read(out/'selection-inputs.json'),'all sealed selection rows')
    reselect(stage,plan,ext.get('extend',[]))
    if stage=='Final':
        from .qualification import equivalent_bonuses
        named=set(lock['records'])|set(lock['aliases'])
        check(lock['aliases'],equivalent_bonuses(named,s.info),'equivalence proof')
    if not read(s.OUT/'protocol.json').get('test_only'):
        from .baselines import comparators
        base=[i for i,r in lock['records'].items() if r.get('original_campaign')!=stage]
        def frozen(i,r):check(lock['records'][i],r,'required historical comparison')
        check(comparators(stage,base,s.info,frozen),lock['historical_comparators'],'historical coverage')
        if stage=='Final':
            from .qualification import EXPECTED
            for i,p in EXPECTED.items():check(lock['records'][i]['registered_parent'],p,'mandatory archive control')

    for i,r in lock['records'].items():
        check(r,s.info(i),'frozen record '+i)
        valid_source(r)

def interactions(stage):
    if stage=='II':
        return {f'{p}-{w}-{s}-{n*24}-{tier}' for p,w,s in c.RUNS if w!=64
                for n,tier in product((1,2),data.TIERS)}
    if stage=='III':
        return {f'{p}-{w}-{ref}-{s}-{n}-{tier}' for p,(w,ref),s,n,tier in product(
            c.ARMS,[(256,128),(256,64),(128,64)],c.SEEDS,(1,2),data.TIERS)}
    return set()

def check_effects(stage,items):
    check(set(items),interactions(stage),'all interaction cells')
    for row in items.values():
        if not -2<=row['completion']<=2:raise ValueError('interaction range')
        check(row['speed'] is not None,row['joint']>=20,'four-way speed support')
        check(row['speed_ci'] is not None,row['joint']>=20,'four-way speed interval')
        if not row['completion_ci'] or not 0<=row['joint']<=row['races']:raise ValueError('support')

def verify_predecessor(stage,lock,proof):
    from . import studies as s
    if not proof.get('verdict') or not proof.get('decisions'):raise ValueError('incomplete predecessor')
    out=s.work(stage)
    if (out/'complete.json').exists():check(read(out/'complete.json'),proof,'immutable completion proof')
    check(s.sealed(stage),lock,'predecessor seal on disk')
    structure(stage,lock)
    check(proof['decisions'],lock['selection'],'choices')
    check(proof['verdict'],checksum(out/'verdict.json'),'verdict hash')
    check(proof['manifest'],checksum(out/'confirmed-receipts.json'),'receipt list')
    verdict=read(out/'verdict.json')
    check(set(verdict['metrics']),set(lock['records']),'metric coverage')
    check(verdict['primary'],lock['primary'],'registered contrast')
    for i,q in verdict['claims'].items():
        if i not in lock['allowed'] and (q.get('champion') or q.get('overall') or q.get('parent_gain')
              or q.get('adjusted_wins') or q.get('supported_wins')):raise ValueError('unqualified promotion '+i)
    if stage!='Final':check(set(verdict['groups']),set(lock['methods']),'paired coverage')
    if interactions(stage):
        check(proof['interactions'],checksum(out/'interactions.json'),'interaction file')
        check_effects(stage,read(out/'interactions.json'))
    manifests=read(out/'confirmed-receipts.json')
    actual={}
    verified={i:{} for i in lock['records']}
    # Test chains have their own Board and receipt root. Open a read-only
    # connection so no retry, repair or mutation can be triggered by verification.
    import sqlite3, contextlib
    ledger=s.OUT if read(s.OUT/'protocol.json').get('test_only') else s.OUT.parent
    with contextlib.closing(sqlite3.connect(('file:'+str(ledger/'work.sqlite')+'?mode=ro'),uri=True)) as db:
        tasks={i:(t,h) for i,t,h in db.execute("SELECT id,token,receipt FROM task WHERE kind='confirm' AND status='done'")}
    for i,rec in lock['records'].items():
        for n in (1,2):
            rows=[]
            for b,t in enumerate(core.STAGES):
                p=data.receipt(out,t,n,i)
                key=f'{i}/{n}/{b}'
                check(checksum(p),proof['receipts'][key],'confirmation receipt')
                job=f'confirm/{stage}/{i}/{b}'
                token,expected=tasks[job]
                ticket=keyfile(ledger/'receipts',job,'.json')
                check(checksum(ticket),expected,'worker receipt')
                signed=read(ticket)
                check((signed['task'],signed['token'],signed['result'][str(n)]),
                      (job,token,proof['receipts'][key]),'scoring task result')
                rows.extend(core.verify_rows(out,t,n,i,rec,panel=partial(c.cases,stage)))
                actual[key if stage=='Final' else str(p.relative_to(out))]=proof['receipts'][key]
            verified[i][n]=rows
            for tier in data.TIERS:
                reported=verdict['metrics'][i][str(n)][tier]
                for col,x in metric(selection.split(rows,tier)).items():
                    check(reported[col],x,'score rebuilt from sealed starts')
        s.beat()
    check(manifests,actual,'receipt manifest')
    from .stats412 import verify
    verify(stage,lock,verdict,verified,read(out/'interactions.json') if interactions(stage) else None,beat=s.beat)
    return sorted(lock['records'])
