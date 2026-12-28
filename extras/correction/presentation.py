"""Verified, incrementally refreshed scientific data. Nothing here decides how to train."""
import csv, json, time, os, fcntl, io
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
from . import viewer

REPORT=OUT/'reports'
def old_label(group,seed,age,stage):
    if stage=='Final':return f'{group}-{seed}-{age}'
    p,w=next((p,w) for p,w,s in RUNS+NEW if group==crit(p,w,s)[0])
    return f'{p}-w{w}-{seed}-{age}'
def packet(split,n,i):
    f=data.receipt(ROOT,split,n,i)
    check(checksum(f),read(f.with_suffix('.proof'))['sha'],'report source')
    return data.verify(read(f),info(i),data.panel(split,n),n)

def curve(career,age,stage):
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
                for tier in data.TIERS:
                    a,b=selection.split(r,tier),selection.split(parent,tier)
                    current=metric(a)
                    comparison=paired(a,b)
                    entry=dict(stage=stage,career=career,seed=s,age=age,id=i,actor=actor,
                               interval_seconds=cost['seconds'],split=split,metres=24*n,tier=tier,
                               n=current['n'],finishes=current['finishes'],rate=current['rate'],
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
    data.freeze(f,output)
    return checksum(f)

def peaks(rows):
    # Report both statistics on an identical set of ages. Avoid taking the best seed per point.
    groups=defaultdict(lambda:defaultdict(dict))
    for r in rows:
        for k in ('rate','historical_rate'):
            if r[k] is None:continue
            groups[r['career'],r['split'],r['metres'],r['tier'],k][r['age']][r['seed']]=r[k]
    result=[]
    for key,series in groups.items():
        ages=sorted(a for a,z in series.items() if set(z)==set(SEEDS))
        if not ages:continue
        mu={a:mean(series[a].values()) for a in ages}
        result.append(dict(career=key[0],panel=key[1],metres=key[2],tier=key[3],source=key[4],
            first=ages[0],last=ages[-1],points=len(ages),peak_of_mean_age=max(mu,key=mu.get),
            peak_of_mean_loss=max(mu.values())-mu[ages[-1]],
            mean_of_seed_losses=mean(max(series[a][s] for a in ages)-series[ages[-1]][s] for s in SEEDS),
            mean_rate=mu[ages[-1]],half_to_end_change=mu[END]-mu[START] if START in mu and END in mu else None))
    return result
def table(name,rows):
    if not rows:return
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=list(rows[0]))
    writer.writeheader();writer.writerows(rows)
    write(REPORT/name,buf.getvalue())
def summary(stage):
    root=work(stage)
    seal=sealed(stage);proof=read(root/'complete.json')
    check(proof['verdict'],checksum(root/'verdict.json'),'publication gate')
    v=read(root/'verdict.json')
    choices=read(root/'selection.json')
    if stage=='III':
        from .history import original_choices
        historical=original_choices(stage)
        data.freeze(REPORT/'original-III-eligibility.json',historical)
    eligible=choices['choices']
    failed=[k for k,q in eligible.items() if not q['eligible']]
    comparisons=[]
    for key,q in eligible.items():
        picked=q['registered'];other=q['qualified']
        for n in ('1','2'):
            a=v['metrics'][picked][n];b=v['metrics'][other][n]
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
                    speed=q['pace'],progress=q['progress'],actor=seal['records'][i]['checksum'],
                    component=seal['records'][i].get('comparison','C or unchanged anchor'),
                    frontier=i in v['frontier'][n] if tier=='ordinary' else None))
    table(stage+'-confirmation.csv',finalists)
    # Show confirmatory results for registered and eligibility-aware selection separately.
    compact=dict(stage=stage,primary=v['primary'],seal=checksum(root/'confirmation-lock.json'),
        size=len(seal['records']),ineligible=failed,n=len(eligible),frontier=v['frontier'],
        champions=[i for i,r in v['claims'].items() if r.get('champion',r.get('overall',False))],
        parent_gains=[i for i,r in v['claims'].items() if r.get('parent_gain')],
        means={k:r['seed_means'] for k,r in v.get('groups',{}).items()},
        principal=v.get('principal'),paired_seeds=v.get('paired_training_seeds'),
        principal_eligibility=choices.get('principal'),seal_sha=checksum(root/'confirmation-lock.json'))
    data.freeze(REPORT/f'{stage}-finding.json',compact)
    return compact
def refresh():
    REPORT.mkdir(exist_ok=True,parents=True)
    with (REPORT/'refresh.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        rows=[q for p in sorted((REPORT/'points').glob('*.json')) for q in read(p)]
        findings=[read(REPORT/f'{s}-finding.json') for s in STUDIES if (REPORT/f'{s}-finding.json').exists()]
        table('trajectory.csv',rows)
        table('stability.csv',peaks(rows))
        doc=(Path(__file__).parent/'display.html').read_text()
        content=dict(curves=rows,findings=findings,seeds=SEEDS)
        write(REPORT/'index.html',doc.replace('/*RESULTS*/',json.dumps(content,allow_nan=False,separators=(',',':')).replace('</','<\\/')))
        return dict(points=len(rows)//36,confirmed=[q['stage'] for q in findings])

def verify_release():
    from .ledger import keyfile
    from .inventory import prior_run
    b=Board()
    tasks=[dict(r) for r in b.db.execute("""SELECT id,status,kind,receipt FROM task WHERE id!='review/package'
       AND kind NOT LIKE 'branch-%' AND kind!='gate'""")]
    receipts={}
    for t in tasks:
        check(t['status'],'done',t['id'])
        p=keyfile(LOCAL/'receipts',t['id'],'.json')
        check(checksum(p),t['receipt'],'task proof')
        receipts[t['id']]=t['receipt']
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
    proof={str(p.relative_to(OUT)):checksum(p) for s in STUDIES for p in
           [work(s)/f for f in ('complete.json','confirmation-lock.json','verdict.json','selection.json')]}
    # No raw data, independent keys or optimizer tensors enter the public summary.
    data.freeze(REPORT/'verification.json',dict(semantics=semantics(),lineage=checksum(OUT/'lineage.json'),
                summary=lineage['summary'],tasks=receipts,checkpoints=checkpoints,proof=proof))
    return dict(verified=checksum(REPORT/'verification.json'),**refresh())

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
