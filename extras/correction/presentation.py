"""Verified, incrementally refreshed scientific data. Nothing here decides how to train."""
import csv, json, time, os, fcntl, io
from functools import lru_cache
from collections import defaultdict
from statistics import mean
from pathlib import Path
from .provenance import LOCAL,OUT,checksum,semantics,check
from .inventory import read,PREVIOUS
from .ledger import Board,atomic
from .contracts import RUNS,NEW,GRID,FIRST,crit,SEEDS,STUDIES,MIX_B,START,END
from .studies import ROOT,info,panels,beat,work,sealed
from finish_line import selection,data
from fixed_race.report import metric
from population.evidence import metric as paired
from .status import write
from . import viewer, analysis41, evidence

REPORT=OUT/'reports'
def old_label(group,seed,age,stage):
    if stage=='Final':return f'{group}-{seed}-{age}'
    p,w=next((p,w) for p,w,s in RUNS+NEW if group==crit(p,w,s)[0])
    return f'{p}-w{w}-{seed}-{age}'
def packet(split,n,i):
    f=data.receipt(ROOT,split,n,i)
    check(checksum(f),read(f.with_suffix('.proof'))['sha'],'report source')
    return data.verify(read(f),info(i),data.panel(split,n),n)

@lru_cache(maxsize=1)
def _sources():
    return {k:r['checksum'] for k,r in read(PREVIOUS['Final']/'shortlist.json')['records'].items()}

def curve(career,age,stage,*,verify=False):
    p=career.split('-')[0]
    output=[]
    for s in SEEDS:
        i=f'{career}-{s}-{age}'
        actor=info(i)['checksum']
        cost=read(ROOT/'training'/career/str(s)/f'cost-{age}.json')
        prior=old_label(career,s,age,stage)
        for split in ('dev','validation'):
            for n in (1,2):
                r=packet(split,n,i)
                parent=packet(split,n,p)
                oldpath=data.receipt(PREVIOUS[stage],split,n,prior)
                old=read(oldpath) if oldpath.exists() else None
                historic_parent=read(data.receipt(PREVIOUS[stage],split,n,p))
                check(historic_parent['checkpoint'],_sources()[p],'historical parent')
                selection.match(parent,historic_parent['rows'])
                for tier in data.TIERS:
                    a,b=selection.split(r,tier),selection.split(parent,tier)
                    current=metric(a)
                    comparison=paired(a,b)
                    entry=dict(stage=stage,career=career,seed=s,age=age,id=i,actor=actor,
                               interval_seconds=cost['seconds'],split=split,metres=24*n,tier=tier,
                               n=current['n'],finishes=current['finishes'],rate=current['rate'],
                               historical_parent_rate=metric(selection.split(historic_parent['rows'],tier))['rate'],
                               parent_actor=info(p)['checksum'],historical_parent=historic_parent['checkpoint'],
                               failed_before_first=sum(not x['finish'] and x['prefix']==0 for x in a),
                               failures=json.dumps(current['failures'],sort_keys=True,separators=(',',':')),
                               failure_bins=json.dumps([sum(not x['finish'] and min(3,max(0,int(x['metres']*4/x['distance'])))==k for x in a) for k in range(4)]),
                               speed=current['pace'],progress=current['progress'],parent_rate=metric(b)['rate'],
                               parent_paired_speed=comparison['pace'],parent_joint=comparison['joint'],
                               historical_id=prior,historical_sha=None,historical_rate=None,
                               historical_speed=None,paired_change=None,joint=None,gains=None,losses=None)
                    if old:
                        before=selection.split(old['rows'],tier)
                        z=paired(a,before)
                        entry.update(historical_sha=old['checkpoint'],historical_rate=metric(before)['rate'],
                                     historical_speed=metric(before)['pace'],paired_change=z['pace'],joint=z['joint'],
                                     gains=sum(x['finish'] and not y['finish'] for x,y in zip(a,before)),
                                     losses=sum(y['finish'] and not x['finish'] for x,y in zip(a,before)))
                    output.append(entry)
        beat()
    check(len(output),36,'matched three-seed curve')
    f=REPORT/'points'/f'{career}-{age}.json'
    if verify:check(read(f),output,'derived checkpoint rows')
    else:data.freeze(f,output)
    return checksum(f)

def peaks(rows):
    return analysis41.stability(rows)[0]

def table(name,rows):
    if not rows:return
    REPORT.mkdir(exist_ok=True,parents=True)
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=list(rows[0]))
    writer.writeheader();writer.writerows(rows)
    write(REPORT/name,buf.getvalue())
def nominee_label(verdict):
    """The sealed validation decision stays fixed even if confirmation is adverse."""
    nominee=verdict['deployed']
    if nominee=='Living':
        return dict(validation_nominee=nominee,confirmation_retention={},
                    recommendation='Retain Living. No challenger qualified on validation.')
    status={n:r['retained'] for n,r in verdict['qualified_principal'].items()}
    check(set(status),{'1','2'},'retention distances')
    if not all(status.values()):
        conclusion='Withheld. The validation nominee failed a confirmation retention check.'
    else:
        conclusion='Retention passed at both distances. No automatic promotion.'
    return dict(validation_nominee=nominee,confirmation_retention=status,recommendation=conclusion)


def summary(stage):
    root=work(stage)
    seal=sealed(stage);proof=read(root/'complete.json')
    check(proof['verdict'],checksum(root/'verdict.json'),'publication gate')
    from . import contracts as c
    c.validate_previous(stage,seal,proof)
    results=[];effects=None
    if stage in ('II','III'):
        effects=checksum(root/'interactions.json')
        check(effects,proof['interactions'],'interaction table')
        records=read(root/'interactions.json')
        evidence.check_effects(stage,records)
        obs,results=analysis41.summarize_effects(records)
        from .stats412 import check_means
        check_means(records,results)
        table(stage+'-interactions.csv',obs)
        table(stage+'-interaction-means.csv',results)
    v=read(root/'verdict.json')
    choices=read(root/'selection.json')
    if stage=='III' and not read(root.parents[1]/'protocol.json').get('test_only'):
        from .history import original_choices
        historical=original_choices(stage)
        data.freeze(REPORT/'original-III-eligibility.json',historical)
    eligible=choices['choices']
    failed=[k for k,q in eligible.items() if not q['eligible']]
    comparisons=[]
    for key,q in eligible.items():
        picked=q['registered'];other=q['qualified']
        for n in ('1','2'):
            aliases=seal.get('aliases',{})
            a=v['metrics'][aliases.get(picked,picked)][n]
            b=v['metrics'][aliases.get(other,other)][n]
            comparisons.append(dict(career=key,metres=24*int(n),passed=q['eligible'],
                registered=picked,qualified=other,ordinary=a['ordinary']['rate'],
                qualified_ordinary=b['ordinary']['rate'],hard=a['hard']['rate'],qualified_hard=b['hard']['rate']))
    table(stage+'-selection.csv',comparisons)
    finalists=[]
    for i,values in v['metrics'].items():
        for n in ('1','2'):
            x=values[n]
            for tier,q in x.items():
                finalists.append(dict(id=i,metres=int(n)*24,tier=tier,n=q['n'],rate=q['rate'],finishes=q['finishes'],
                    allowed=i in seal['allowed'],speed=q['pace'],progress=q['progress'],actor=seal['records'][i]['checksum'],
                    component=seal['records'][i].get('comparison','C or unchanged anchor'),
                    frontier=i in v['frontier'][n] if tier=='ordinary' else None))
    table(stage+'-confirmation.csv',finalists)
    pairs=[]
    for i,targets in v['pairs'].items():
        for j,groups in targets.items():
            for n,r in groups.items():
                for t in data.TIERS:
                    a=r[t]
                    pairs.append(dict(candidate=i,reference=j,metres=int(n)*24,tier=t,
                        completion_change=a['finish_change'],joint=a['joint'],
                        speed_change=a['pace_change'] if a['joint']>=20 else None,
                        retained=r['retained'],hard_warning=r['hard_warning'],allowed=i in seal['allowed']))
    table(stage+'-pairs.csv',pairs)
    # Show confirmatory results for registered and eligibility-aware selection separately.
    compact=dict(stage=stage,primary=v['primary'],seal=checksum(root/'confirmation-lock.json'),
        size=len(seal['records']),ineligible=failed,n=len(eligible),frontier=v['frontier'],
        champions=[i for i,r in v['claims'].items() if r.get('champion',r.get('overall',False))],
        parent_gains=[i for i,r in v['claims'].items() if r.get('parent_gain')],
        means={k:r['seed_means'] for k,r in v.get('groups',{}).items()},
        principal=v.get('principal'),paired_seeds=v.get('paired_training_seeds'),
        aliases=seal.get('aliases',{}),interactions=results,interactions_sha=effects,deployment=choices.get('deployment',{}),
        families=choices.get('families',{}),deployed=v.get('deployed'),qualified_principal=v.get('qualified_principal'),
        principal_eligibility=choices.get('principal'),seal_sha=checksum(root/'confirmation-lock.json'))
    if stage=='Final':compact.update(nominee_label(v))
    target=REPORT/f'{stage}-finding.json'
    if stage=='Final' and target.exists() and read(root.parents[1]/'protocol.json').get('test_only'):
        old=read(target)
        if 'validation_nominee' not in old:
            # Resumed diagnostic runs keep the entire earlier signed summary.
            check(old,json.loads(json.dumps({k:v for k,v in compact.items() if k not in ('validation_nominee','confirmation_retention','recommendation')})),
                  'replayed diagnostic summary')
            target=REPORT/'Final-finding-412.json'
    data.freeze(target,compact)
    return compact
def refresh():
    REPORT.mkdir(exist_ok=True,parents=True)
    with (REPORT/'refresh.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        rows=[q for p in sorted((REPORT/'points').glob('*.json')) for q in read(p)]
        findings=[read(REPORT/f'{s}-finding.json') for s in STUDIES if (REPORT/f'{s}-finding.json').exists()]
        table('trajectory.csv',rows)
        aggregate,individual=analysis41.stability(rows)
        table('stability.csv',aggregate)
        table('stability-seeds.csv',individual)
        doc=(Path(__file__).parent/'display.html').read_text()
        content=dict(curves=rows,stability=aggregate,findings=findings,seeds=SEEDS)
        write(REPORT/'index.html',doc.replace('/*RESULTS*/',json.dumps(content,allow_nan=False,separators=(',',':')).replace('</','<\\/')))
        return dict(points=len(rows)//36,confirmed=[q['stage'] for q in findings])

def verify_release():
    from . import contracts as c, closeout
    from .provenance import EXTRAS
    from .guard import check_access
    check_access(delivery=True)
    from .ledger import keyfile
    from .inventory import prior_run
    b=Board()
    tasks=[dict(r) for r in b.db.execute("""SELECT id,status,kind,receipt,params,token FROM task WHERE id!='review/package'
       AND (kind NOT LIKE 'branch-%' OR kind IN ('branch-gap','branch-route','branch-ready','branch-plan'))
       AND kind NOT IN ('gate','audit41','exhibit41')""")]
    receipts={}
    for t in tasks:
        check(t['status'],'done',t['id'])
        p=keyfile(LOCAL/'receipts',t['id'],'.json')
        check(checksum(p),t['receipt'],'task proof')
        p0=read(p)
        check((p0['token'],p0['task']),(t['token'],t['id']),'registered receipt')
        receipts[t['id']]=t['receipt']
    wanted=closeout.cells()
    expected={f'{k}-{age}.json' for k,_,age,_,_,_ in wanted}
    check({p.name for p in (REPORT/'points').glob('*.json')},expected,'exact point coverage')
    rows=[q for p in (REPORT/'points').glob('*.json') for q in read(p)]
    check(len(rows),510*12,'all paired measurements')
    lineage=read(OUT/'lineage.json')
    # Validate that every training state still resolves to the verified actor.
    checkpoints={}
    from .ancestry import validate
    for key in receipts:
        if key.startswith('fit/'):
            _,g,s,a=key.split('/')
            path=ROOT/'training'/g/s
        elif key.startswith('prior/'):
            k,a=key[6:].rsplit('/',1)
            path=prior_run(k)
        else:continue
        rec=validate(path,int(a))
        actual=read(keyfile(LOCAL/'receipts',key,'.json'))['result']
        for col in rec:check(rec[col],actual[col],'checkpoint record')
        checkpoints[key]=rec
        if len(checkpoints)%25==0:beat()
    check(sum(k.startswith('fit/') for k in checkpoints),510,'core checkpoints')
    # Reconstruct every table from its registered inputs. A receipt for a
    # report job alone cannot certify the numeric contents of its output.
    for t in tasks:
        if t['kind']=='report':
            q=json.loads(t['params'])
            actual=read(keyfile(LOCAL/'receipts',t['id'],'.json'))['result']
            check(curve(**q,verify=True),actual['sha'],'curve receipt')
            beat()
    closeout.verify_cells(rows,checkpoints)
    proof={}
    for stage in STUDIES:
        base=work(stage)
        f=base/'complete.json'
        actual=read(keyfile(LOCAL/'receipts','complete/'+stage,'.json'))['result']
        check(actual['proof'],checksum(f),'completion receipt')
        # summary() reruns the complete predecessor and independent arithmetic checks.
        check(evidence.validation(stage),read(base/'selection-inputs.json'),'validation hash set')
        for item in closeout.required_proofs(stage):
            proof[item]=checksum(OUT/item)
        findings=summary(stage)
        check(read(keyfile(LOCAL/'receipts','publication/'+stage,'.json'))['result']['findings'],
              json.loads(json.dumps(findings)),'published findings')
        beat()
    refreshed=refresh()
    exports=closeout.output_hashes(REPORT)
    frozen=dict(semantics=semantics(),lineage=checksum(OUT/'lineage.json'),
                summary=lineage['summary'],tasks=receipts,checkpoints=checkpoints,proof=proof,
                outputs=exports,build=checksum(LOCAL/'r41/active.json'))
    closeout.package(frozen)
    check_access(delivery=True)
    check(closeout.output_hashes(REPORT),exports,'stable exports')
    data.freeze(REPORT/'verification.json',frozen)
    return dict(verified=checksum(REPORT/'verification.json'),**refreshed)

def publish(task,kind,q,pause):
    if kind=='catalogue':
        if 'anchor' in q:return panels(q['anchor'],('dev','validation'))
        return viewer.confirmed(q['stage'])
    if kind=='replay':
        return viewer.anchors(['Living',*viewer.ARMS]) if q.get('anchors') else viewer.anchors(['Living','Fast'],True)
    if kind=='report':
        proof=curve(**q)
        progress=refresh()
        return dict(sha=proof,progress=progress,exhibit=viewer.checkpoint(q['career'],q['age']))
    if kind=='publish':
        r=summary(q['stage'])
        return dict(findings=r,progress=refresh())
    if kind=='report-end':return verify_release()
    raise ValueError(kind)
