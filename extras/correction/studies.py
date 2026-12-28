"""Final Robustness and the three critic stages, with a common verified v2 development store."""
from functools import partial
from pathlib import Path
from itertools import product
from unittest.mock import patch
import os,time
from . import contracts as c,graph,ancestry,qualification
from .provenance import OUT,TRAIN_END,check,digest,checksum,semantics
from .inventory import read,F,PREVIOUS,resolve,valid_source,prior_run
from .ledger import Board,atomic
from finish_line import data,practice,selection,research,screen,confirm as final
from critic_study import core,route,learning,confirm as study
from tier1.common import stamp
from fixed_race.report import metric
from .contracts import FIRST,GRID,SEEDS,START,END,ARMS,STUDIES,ORIGINAL,MIX_B,PRIMARY
from .ancestry import beat
freeze=data.freeze
ROOT=OUT/'common'

def work(stage):return OUT/'studies'/stage
def folder(career,seed):return ROOT/'training'/career/str(seed)
def info(i):return read(ROOT/'records'/f'{i}.json')
def put(i,rec):
    if Path(i).name!=i:raise ValueError(i)
    freeze(ROOT/'records'/f'{i}.json',rec)

def parents(book):
    old=read(F/'shortlist.json')['records']
    records={i:resolve(book,old[i]) for i in ('Living','Fast','Living2')}
    for role,r in records.items():
        if not r.get('source_v1'):raise ValueError('ancestor was not rebuilt')
        if role!='Living':
            block,seed,age,_,sha=c.REFS[role]
            check((r['seed'],r['age'],r['source_v1']),(seed,age,sha),'reconstructed role')
            r['parent']=records['Living']
    data.interpolate(ROOT/'mix',records)
    for i,r in records.items():
        if i.startswith('Mix'):
            r['registered_parent']='Living'
            r['contributors']={k:records[k]['checksum'] for k in ('Living','Fast')}
            r['fraction_fast']=int(i[-1])/4
            r.pop('source_v1',None)
        elif i!='Living':r['registered_parent']='Living'
        valid_source(r)
        put(i,r)
    return {i:data.identity(r) for i,r in records.items()}

def spec(book,career,s):
    p=career.split('-')[0]
    g=career if career in ORIGINAL else c.crit(p,64,s)[0]
    old=book['final'][g+'/'+str(s)]['job']
    base=dict(old,parent=info(p))
    if old['teacher']:base['teacher']=base['parent']
    check(base,practice.spec(base['parent'],s,base['arm'],base['bonus'],base['cfg']['lam'],base['kl']),'matched config')
    if g!=career:
        w=int(career.split('-w')[1])
        if (p,w,s) not in c.RUNS+c.NEW:raise ValueError('unregistered critic width')
        base['cfg']=dict(base['cfg'],critic=w)
    return base

def fit(book,career,seed,age,owner):
    p=folder(career,seed)
    job=spec(book,career,seed)
    freeze(p/'job.json',job)
    if age!=FIRST[0]:ancestry.validate(p,GRID[GRID.index(age)-1])
    if not (p/f'cost-{age}.json').is_file():practice.train(p,age,TRAIN_END)
    if not (p/f'cost-{age}.json').is_file():return None
    rec=ancestry.validate(p,age)
    check(rec['actor'],read(p/f'cost-{age}.json')['policy_sha'],'cost and actor')
    if career not in ORIGINAL:
        source=folder(c.crit(career.split('-')[0],64,seed)[0],seed)
        check(read(p/'init.json'),read(source/'init.json'),'frozen actor parity')
    i=graph.age_id(career,seed,age)
    r=data.snapshot(p/f'policy-{age}.json',career+'-'+str(seed))
    put(i,dict(r,experiment=career,arm=job['arm'],base_id=career.split('-')[0]))
    return dict(rec,owner=owner,id=i)

def archive(book):
    old=read(F/'shortlist.json')['records']
    # The development scan defines eligibility. Do not replay historical test scores.
    names=[]
    roles=qualification.archive_roles(old)
    for i,rec in sorted(old.items(),key=lambda q:0 if q[0]=='Wide' else 1 if q[0]=='Geometry' else 2):
        if rec.get('experiment'):continue
        if i in ('Living','Fast','Living2','Mix1','Mix2','Mix3'):
            r=info(i)
        else:
            r=resolve(book,rec)
            if rec['group'] in ('hpo-wide','frozen-geometry-pilot','tier1','continuation') and not r.get('source_v1'):
                raise RuntimeError('unresolved ancestor '+i)
            if r.get('parent'):r=dict(r,parent=resolve(book,r['parent']))
            if i in roles:r=qualification.bind(i,r,roles[i],old,info(roles[i]))
            put(i,r)
        names.append(i)
    check(set(selection.REFS)-set(names),set(),'anchor coverage')
    names.sort()
    freeze(ROOT/'parent-roles.json',roles)
    freeze(ROOT/'archive.json',names)
    return names

def score(i,t,n,out=None,stage=None):
    if out is None:out=ROOT
    path=data.receipt(out,t,n,i)
    rec=info(i)
    panel=partial(c.cases,stage) if stage else core.cases
    if not path.exists():
        core.evaluate(out,t,n,i,rec,panel=panel)
    if not path.with_suffix('.proof').exists():
        # No proof means a crash between file publication and sidecar creation.
        # Independently validate every field, then rebuild only the lost proof.
        packet=read(path)
        data.verify(packet,rec,panel(t,n),n)
        if stage:check(packet['lock'],checksum(out/'confirmation-lock.json'),'confirmation seal')
        freeze(path.with_suffix('.proof'),dict(sha=checksum(path)))
    core.verify_rows(out,t,n,i,rec,panel=panel)
    beat()
    return checksum(path)

def panels(i,stages):
    return {t:[score(i,t,n) for n in (1,2)] for t in stages}

def measure(career,seed,age):
    i=graph.age_id(career,seed,age)
    r=panels(i,('dev','validation'))
    if career not in ORIGINAL or career in c.SHARED:
        target=ROOT/'diagnostics'/f'{i}.json'
        p=folder(career,seed)
        if not target.exists():learning.probe(p,age,target)
        check(read(target)['state'],checksum(p/f'state-{age}.pt'),'critic packet')
        r['diagnostics']=checksum(target)
    return r

def nominate():
    archive=read(ROOT/'archive.json')
    rec={i:info(i) for i in archive}
    table=selection.stats(ROOT,'dev',rec)
    check(set(table),set(rec),'screen receipts')
    ids=set(selection.nominees(ROOT,rec,table))
    kids=[graph.age_id(*a) for a in product(ORIGINAL,SEEDS,FIRST)]
    ktable=selection.stats(ROOT,'dev',kids)
    check(set(ktable),set(kids),'complete Final points')
    allrows={**rec,**{k:info(k) for k in kids}}
    ids.update(selection.nominees(ROOT,allrows,{**table,**ktable}))
    ids.update(kids)
    freeze(ROOT/'validation.json',sorted(ids))
    return ids-set(kids)

def depth():
    # Decision owns any admitted 6x8 depth jobs directly. No call to the II coordinator.
    # Keep the original development decision. Its old calendar date has
    # elapsed in this replication. Both outcomes retain all II budgets.
    with patch.object(route,'folder',lambda out,p,w,s,a:folder(c.crit(p,w,s)[0],s)), \
         patch.object(route,'TARGET',TRAIN_END), patch.object(route,'TRAIN_STOP',TRAIN_END):
        extension=route.extension(ROOT)
    return extension['extend']

def qualified_final():
    ids=read(ROOT/'validation.json')
    records={i:info(i) for i in ids}
    table=selection.stats(ROOT,'validation',ids)
    check(set(table),set(ids),'Final validation')
    methods=[graph.age_id(f'Fast-{arm}-speed0.1-gae0.995-kl0',s,START) for s in SEEDS for arm in 'BC']
    original=selection.shortlist(ROOT,records,table,methods)
    picks={}
    for g,s in product(ORIGINAL,SEEDS):
        opts=sorted(graph.age_id(g,s,a) for a in FIRST)
        picks[f'{g}/{s}']=c.pick(opts,g.split('-')[0],partial(c.final_quality,table))
    allkids=sorted([i for i in ids if records[i].get('experiment')]+['Mix1','Mix2','Mix3'])
    principal=c.pick(allkids,'Living',partial(c.final_quality,table))
    check(principal['registered'],original['primary'],'Final selection parity')
    # Fixed reference carried even if never nominated. Always score the paired incumbent.
    entrants=set(original['names'])|{MIX_B,principal['qualified'],'Living','Fast','Living2','Geometry','Wide','Mix2'}
    for pick in picks.values():entrants.update((pick['registered'],pick['qualified']))
    entrants.update(records[i]['base_id'] for i in list(entrants) if 'base_id' in records[i])
    families=qualification.families(records,table)
    for item in families.values():entrants.add(item['registered'])
    for i in list(entrants):
        if records[i].get('registered_parent'):entrants.add(records[i]['registered_parent'])
    # Even when a strong descriptive specialist wins a role, it cannot bypass validation.
    allowed=sorted(i for i in entrants if i!='Living' and c.final_quality(table,i)[0]
                   and (records[i].get('experiment') or i in ('Mix1','Mix2','Mix3') or
                        any(v['deployment']==i for v in families.values())))
    if not principal['eligible']:allowed=[]
    return dict(choices=picks,principal=principal,original=original,families=families,allowed=allowed),sorted(entrants)

def sealed(stage):
    out=work(stage)
    lock=read(out/'confirmation-lock.json')
    for k in ('protocol','selection','extension'):
        check(lock[k],checksum(out/f'{k}.json'),'locked '+k)
    check(lock['identities'],{i:data.identity(r) for i,r in lock['records'].items()},'roster identities')
    return lock

def seal(stage):
    out=work(stage)
    if (out/'confirmation-lock.json').is_file():
        from . import evidence
        lock=sealed(stage)
        evidence.structure(stage,lock)
        check(evidence.validation(stage),read(out/'selection-inputs.json'),'immutable selection evidence')
        return lock
    if any((out/'races').glob('fresh*')):raise RuntimeError('unsealed confirmation rows')
    from . import evidence
    inputs=evidence.validation(stage)
    freeze(out/'selection-inputs.json',inputs)
    prior=None
    if stage=='Final':
        selection_data,ids=qualified_final()
        fields=dict(selection_data['original'])
        fields.update(names=ids,references=fields['historical'],allowed=selection_data['allowed'],
                      qualified_primary=selection_data['principal']['qualified'])
        aliases=qualification.equivalent_bonuses(ids,info)
        if fields['primary'] in aliases or fields['qualified_primary'] in aliases:
            raise ValueError('noncanonical principal')
        fields['aliases']=aliases
        fields['allowed']=sorted({aliases.get(i,i) for i in fields['allowed']})
        ids=[i for i in ids if i not in aliases]
        extra=dict(original_arms=ORIGINAL)
    else:
        previous=STUDIES[STUDIES.index(stage)-1]
        proof=read(work(previous)/'complete.json')
        refs=c.validate_previous(previous,sealed(previous),proof)
        prior=checksum(work(previous)/'complete.json')
        extension=read(ROOT/'extension.json')
        extra=dict(extend=extension['extend'],source=checksum(ROOT/'extension.json'),predecessor=prior)
        if stage=='I':extra.update(extension)
        grid=FIRST if stage=='I' else GRID
        runs=c.RUNS+(c.NEW if stage=='III' else ())
        choices=[c.label(*r,a) for r in runs for a in grid]
        table=selection.stats(ROOT,'validation',choices+list(ARMS))
        check(set(table),set(choices)|set(ARMS),'equal search grid')
        selection_data=c.width_selection(stage,table,ROOT,extension['extend'])
        methods=selection_data['methods']
        entrants={i for group in methods.values() for q in group for i in (q['parent'],q['treatment'],q['control'])}
        entrants.update([MIX_B,*refs])
        # Each previous fixed endpoint is also present if a validation winner changes.
        endpairs={c.label(*r,END):c.label(*r,START) for r in runs} if stage in ('II','III') else {}
        entrants.update(endpairs);entrants.update(endpairs.values())
        ids=sorted(entrants)
        fields=dict(references=refs,primary=PRIMARY[stage],methods=methods,
                    nominees=selection_data['nominees'],endpoints=endpairs,
                    deployment=selection_data['deployment'],
                    allowed=sorted(i for i in selection_data['deployment'].values() if i))
    from .baselines import comparators
    anchors=comparators(stage,ids,info,put)
    ids=sorted(set(ids)|set(anchors))
    fields['historical_comparators']=anchors
    fields['references']=sorted(set(fields['references'])|set(anchors))
    if stage=='Final':
        fields.update(names=ids,historical=fields['references'])
    records={i:info(i) for i in ids}
    for r in records.values():valid_source(r)
    freeze(out/'protocol.json',dict(stage=stage,registration=checksum(OUT/'protocol.json'),prior=prior,primary=PRIMARY[stage]))
    freeze(out/'extension.json',extra)
    freeze(out/'selection.json',selection_data)
    lock=dict(study=stage,inputs=checksum(out/'selection-inputs.json'),**fields,records=records,keys=[c.race_keys(stage,b) for b in range(3)],
              identities={i:data.identity(r) for i,r in records.items()},
              **{k:checksum(out/f'{k}.json') for k in ('protocol','selection','extension')})
    evidence.structure(stage,lock)
    freeze(out/'confirmation-lock.json',lock)
    return sealed(stage)

def confirmed(stage):
    out=work(stage)
    lock=sealed(stage)
    checks={}
    verify=partial(core.verify_rows,panel=partial(c.cases,stage))
    metrics={};evidence={}
    for i,r in lock['records'].items():
        metrics[i]={};evidence[i]={}
        for n in (1,2):
            rows=[]
            for b,t in enumerate(core.STAGES):
                rows.extend(verify(out,t,n,i,r))
                checks[f'{i}/{n}/{b}']=checksum(data.receipt(out,t,n,i))
            check(len({x['key'] for x in rows}),3*study.BLOCK_SIZE,'fresh replications')
            if stage=='Final':
                evidence[i][n]=rows
                metrics[i][n]={k:study.combined(selection.split(rows,k)) for k in data.TIERS}
        beat()
    if stage=='Final':
        freeze(out/'confirmed-receipts.json',checks)
        if not (out/'verdict.json').exists():final.assess(out,lock['records'],lock,metrics,evidence)
    else:
        study.assess(out,lock,verify=verify)
        if stage=='II':
            from critic_depth import confirmation
            with patch.object(confirmation,'label',lambda r,a:c.label(*r,a)):
                confirmation.assess(out,lock)
        if stage=='III':
            from critic_matrix import confirmation
            with patch.object(confirmation,'LABEL',lambda r,a:c.label(*r,a)):
                confirmation.interactions(out)
    proof=dict(study=stage,seal=digest(lock),receipts=checks,verdict=checksum(out/'verdict.json'),
               decisions=lock['selection'],manifest=checksum(out/'confirmed-receipts.json'))
    if stage in ('II','III'):proof['interactions']=checksum(out/'interactions.json')
    c.validate_previous(stage,lock,proof)
    freeze(out/'complete.json',proof)
    return lock,proof

def run(task,kind,book,q,pause):
    if kind.startswith('branch-'):
        from .conditional import run as conditional
        return conditional(task,kind,q)
    if kind=='parents':return parents(book)
    if kind=='fit':return fit(book,**q)
    if kind=='measure':return measure(**q)
    if kind=='screen':return panels(q['i'],('dev',))
    if kind=='validate':return panels(q['i'],('validation',))
    if kind=='confirm':
        stage=q['stage'];lock=sealed(stage)
        check(q['seal'],digest(lock),'admitted confirmation')
        i=q['i']
        check(lock['records'][i],info(i),'immutable inference record')
        return {n:score(i,'fresh'+str(q['block']),n,work(stage),stage) for n in (1,2)}
    b=Board()
    if kind=='roster':
        ids=archive(book)
        with b.transaction():
            graph.register_archive(b,ids)
            from .conditional import gaps
            gaps(b,0,'roster')
        return dict(entrants=len(ids))
    if kind=='nominate':
        ids=nominate()
        with b.transaction():graph.validate(b,ids)
        return dict(archive_validation=len(ids))
    if kind=='depth':
        ext=depth()
        with b.transaction():graph.admit_depth(b,ext)
        return dict(extend=ext)
    if kind=='seal':
        stage=q['stage'];lock=seal(stage)
        with b.transaction():graph.confirmation(b,stage,lock)
        return dict(roster=len(lock['records']),seal=digest(lock))
    if kind=='complete':
        stage=q['stage'];lock,proof=confirmed(stage)
        ext=read(ROOT/'extension.json')['extend'] if stage!='Final' else []
        graph.register_child(b,stage,lock,proof,ext)
        with b.transaction():
            b.add('publication/'+stage,'publish',14,dict(stage=stage),[task])
            if stage=='III':
                b.add('conditional','branch-start',55,{},[task,'review/package','verified/legacy-finals','verified/earlier','spacing/complete',
                         'events/v1/independent','events/v2/independent'])
        return dict(stage=stage,seal=digest(lock),proof=checksum(work(stage)/'complete.json'))
    raise ValueError(kind)
