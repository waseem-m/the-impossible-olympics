"""Publish separate panels. Only a completed verdict may supply confirmation points."""
import csv
from collections import defaultdict
from datetime import datetime
import io
from statistics import mean, pstdev

from critic_study import core, report as previous
from finish_line import data, selection
from fixed_race.report import metric
from hpo.design import TZ
from tier1.common import read, safe_write, save, sha
from . import figures
from .design import (GRID, ALL, NEW, HALF, END, LABEL, LOCAL, PANELS, PRIMARY,
                     depth, where, root, record, verify_panel)

NAMES={'dev':'development','validation':'validation'}


def write(path,text):
    safe_write(path,lambda f:f.write(text.encode()),replace=True)


def table(name,items):
    if not items:
        return
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=list(dict.fromkeys(k for row in items for k in row)))
    writer.writeheader()
    writer.writerows(items)
    write(LOCAL/name,buf.getvalue())


def fixture(out):
    """Fixed regression anchor from II at exactly 22,020,096, never a selection input."""
    checks={}
    age=22020096
    for t,expected in [('dev',[(98,108),(40,72)]),('validation',[(267,288),(82,144)])]:
        xs=[]
        for s in core.SEEDS:
            run=('Mix2',256,s)
            xs.extend(verify_panel(out,t,2,LABEL(run,age),record(out,run,age)))
        actual=[(sum(int(x['finish']) for x in v),len(v))
                for v in (selection.split(xs,k) for k in ('ordinary','hard'))]
        if [b for a,b in actual]!=[b for a,b in expected]:
            raise ValueError(f'{t} Mix2-256 panel regression: {actual}')
        checks[t]=actual
    return checks


def points(out,age):
    # Reuse immutable per-stage reductions during figure refresh.
    manifest=out/'rungs'/f'{age}.json'
    fingerprint=sha(manifest)[:20]
    cache=LOCAL/'cache'/f'{age}-{fingerprint}.json'
    if cache.exists():
        return read(cache)
    course,probes,cost=[],[],[]
    for run in ALL:
        p,w,s=run
        i=LABEL(run,age)
        base=dict(id=i,parent=p,width=w,seed=s,age=age)
        path=where(out,run,age)
        rec=read(out/'diagnostics'/f'{i}.json')
        probes.append(dict(base,**previous.gradients(path,age),
                           **{k:rec[k] for k in ('rmse','bias','explained_variance','actor_delta_l2')},
                           **{k:rec['phases'].get(k,{}).get('rmse')
                              for k in ('approach','crossing','landing','other')}))
        job=read(path/f'cost-{age}.json')
        cost.append(dict(base,reused=run not in NEW,decisions=age-max([a for a in GRID if a<age],default=0),
                         worker_s=job['seconds'],calibration_s=rec['seconds'],policy=job['policy_sha'],
                         state=rec['state'],inherited=core.spec(p,64,s)['parent'].get('age')))
        for t in PANELS:
            for n in (1,2):
                xs=data.rows(out,t,n,i)
                refs={'parent':p,'control':LABEL((p,64,s),age),'ref128':LABEL((p,128,s),age)}
                baselines={k:data.rows(out,t,n,j) for k,j in refs.items()}
                for tier in data.TIERS:
                    v=selection.split(xs,tier)
                    row=dict(base,panel=NAMES[t],distance=n*24,tier=tier,**metric(v))
                    for k,x in baselines.items():
                        q=selection.delta(v,selection.split(x,tier))
                        row[k+'_delta']=q['f']
                        row[k+'_joint']=q['joint']
                        row[k+'_speed']=q['speed'] if q['joint']>=20 else None
                    course.append(row)
    save(cache,[course,probes,cost],replace=True)
    return course,probes,cost


def summarize(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r['parent'],r['width'],r['seed'],r['distance'],r['tier']].append(r)
    result=[]
    for key,group in groups.items():
        series=sorted(group,key=lambda x:x['age'])
        end=series[-1]
        peak=max(series,key=lambda x:x['rate'])
        last=[r['rate'] for r in series[-4:]]
        result.append(dict(zip(('parent','width','seed','distance','tier'),key),
            panel=end['panel'],age=end['age'],peak_age=peak['age'],peak=peak['rate'],
            last=end['rate'],loss=peak['rate']-end['rate'],auc=end['completion_auc'],
            trained_peak_loss=peak['rate']-end['rate'],parent_inclusive_loss=end['loss_from_peak'],
            max_drawdown=max(x['loss_from_peak'] for x in series),
            last_four_mean=mean(last) if len(last)==4 else None,
            last_four_sd=pstdev(last) if len(last)==4 else None,
            late_recovery=end['rate']-min(x['rate'] for x in series if x['age']>=HALF)
                          if end['age']>=HALF else None))
    return result


def percent(v):
    return 'insufficient joint finishes' if v is None else f'{100*v:+.1f}%'


def confirmed(out,panels,lines):
    v=read(out/'verdict.json')
    seal=read(out/'confirmation-lock.json')
    assert v['manifest']==sha(out/'confirmed-receipts.json')
    assert len(read(out/'confirmed-receipts.json'))==6*len(seal['records'])
    effects=list(read(out/'interactions.json').values())
    folder='confirmation/'
    table(folder+'duration.csv',effects)
    table(folder+'athletes.csv',[dict(panel='confirmation',id=i,distance=24*int(n),tier=t,**m)
          for i,row in v['metrics'].items() for n,tiers in row.items() for t,m in tiers.items()])
    pairs=[]
    for i,refs in v['pairs'].items():
        for j,results in refs.items():
            for n,cmp in results.items():
                for t in data.TIERS:
                    pairs.append(dict(panel='confirmation',id=i,reference=j,distance=int(n)*24,tier=t,
                       strict=cmp['strict'],practical=cmp['practical'],retention=cmp['retained'],
                       hard_warning=cmp['hard_warning'],holm_ordinary=cmp.get('holm'),**cmp[t]))
    table(folder+'paired.csv',pairs)
    table(folder+'selection.csv',[dict(career=k,id=i,nominee=i in seal['nominees'].values())
                                  for k,i in seal['selected'].items()])
    chosen=set(seal['selected'].values())
    dev={(q['id'],q['distance'],q['tier']):q for q in panels['dev']}
    gaps=[]
    for r in panels['validation']:
        i=r['id']
        if i not in chosen and r['age'] not in (HALF,END):
            continue
        d=dev[i,r['distance'],r['tier']]
        f=v['metrics'][i][str(r['distance']//24)][r['tier']]
        gaps.append(dict(id=i,distance=r['distance'],tier=r['tier'],selected=i in chosen,
            development=d['rate'],validation=r['rate'],confirmation=f['rate'],
            val_minus_dev=r['rate']-d['rate'],fresh_minus_val=f['rate']-r['rate'],
            development_pace=d['pace'],validation_pace=r['pace'],confirmation_pace=f['pace']))
    table(folder+'generalization.csv',gaps)
    lines+=['','## Independent confirmation · 528 scenarios per length per athlete','',
            'All differences below are means of three paired seed contrasts against the named width. '
            'They describe this lineage. Pace uses joint finishes only and requires at least 20 per seed. '
            'Individual policy intervals describe scenario uncertainty.',
            '', '| Width contrast | Distance | Ordinary Δ (pp) | Pace Δ | Hard Δ (pp) |',
            '|---|---:|---:|---:|---:|']
    contrasts=[]
    for k in sorted(v['groups'],key=lambda k:(k not in PRIMARY,k)):
        g=v['groups'][k]
        for n,m in g['seed_means'].items():
            supported=all(v['pairs'][row['treatment']][row['control']][n]['ordinary']['joint']>=20
                          for row in g['paired_seeds'])
            pace=m['paired_speed']['mean'] if supported else None
            contrasts.append(dict(group=k,distance=int(n)*24,primary=k in PRIMARY,
                                  completion=m['finish']['mean'],pace=pace,hard=m['hard']['mean'],
                                  completion_seeds=m['finish']['values'],pace_seeds=m['paired_speed']['values']))
            if k in PRIMARY or k.endswith('-selected'):
                lines.append(f"|{k}|{int(n)*24} m|{100*m['finish']['mean']:+.1f}|{percent(pace)}|"
                             f"{100*m['hard']['mean']:+.1f}|")
    table(folder+'groups.csv',contrasts)
    added={i:c for i,c in v['claims'].items() if i not in seal['references']}
    lines+=['','### New 256-wide candidates against the frozen field','']
    for title,items in [
        ('Supported gain over parent',[i for i,c in added.items() if c['parent_gain']]),
        ('Supported control win only',[i for i,c in added.items() if c['beats_control'] and not c['parent_gain']]),
        ('Supported wins over Mix2-B',[i for i,c in added.items() if depth.MIX_B in c['supported_wins']]),
        ('Observed 24 m frontier additions',[i for i,c in added.items() if c['frontier']['1']['observed_extension']]),
        ('Observed 48 m frontier additions',[i for i,c in added.items() if c['frontier']['2']['observed_extension']]),
        ('Champions against all locked competitors',[i for i,c in added.items() if c['champion']])]:
        lines.append('- '+title+' — '+(', '.join(sorted(items)) or 'none established'))
    lines+=['','Control-only wins may reflect reduced deterioration. Frontier membership is descriptive. '
             'See confirmation/paired.csv for both distances, guards, 97.5% intervals and Holm tests. '
             'Duration interactions use common four-way finishers. Actor and critic gradients share clipping. '
             'Fast uses B practice while Living2 and Mix2 use C, so cross-parent differences are exploratory.']
    figures.confirmed(LOCAL/'confirmation',v,seal,effects,gaps)


def render(out,age,final=False):
    anchors=fixture(out)
    data_by_age=[points(out,a) for a in GRID if a<=age]
    course,probes,cost=([r for part in data_by_age for r in part[j]] for j in range(3))
    new=[r for r in cost if not r['reused']]
    assert sum(x['decisions'] for x in new)==6*age
    lines=['# Critic capacity III · '+('complete' if final else 'intermediate'), '',
        datetime.now(TZ).isoformat(timespec='minutes'), '',
        f"Matched checkpoint {age:,}. New training {6*age:,} / {6*END:,} decisions. "
        f"Reused {21*age:,}. Worker time on completed new increments {sum(r['worker_s'] for r in new)/3600:.2f} h. "
        f"New probes {sum(r['calibration_s'] for r in new)/3600:.2f} h.",
        '','The 256 vs 128 fixed endpoint at 25.17M is primary for Fast Living and Living2. '
        'Validation chooses checkpoints. Development peaks describe dynamics.']
    table('diagnostics/critic.csv',probes)
    table('diagnostics/costs.csv',cost)
    panels={}
    for t in PANELS:
        name=NAMES[t]
        xs=[r for r in course if r['panel']==name]
        previous.longitudinal(xs)
        panels[t]=xs
        summary=summarize(xs)
        table(name+'/curves.csv',xs)
        table(name+'/stability.csv',summary)
        lines+=['','## '+name.title()+' · three-seed completion and successful speed','',
                '| Parent | Width | m | Tier | Finishes | Speed (m/s) | Peak loss (pp) |',
                '|---|---:|---:|---|---:|---:|---:|']
        groups=defaultdict(list)
        for r in xs:
            if r['age']==age and r['tier']!='nominal':
                groups[r['parent'],r['width'],r['distance'],r['tier']].append(r)
        for (p,w,n,k),rs in sorted(groups.items()):
            assert len(rs)==3
            pace='—' if any(r['pace'] is None for r in rs) else f"{mean(r['pace'] for r in rs):.2f}"
            lines.append(f"|{p}|{w}|{n}|{k}|{sum(r['finishes'] for r in rs)}/{sum(r['n'] for r in rs)}|"
                         f"{pace}|{100*mean(r['loss_from_peak'] for r in rs):.1f}|")
        figures.curves(LOCAL/name,xs,summary,t,age)
    figures.diagnostics(LOCAL/'diagnostics',probes)
    if final:
        assert age==END
        confirmed(out,panels,lines)
        secs=sum(read(f)['worker_seconds'] for t in core.STAGES for f in (out/'races'/t).glob('*/*.json'))
        lines+=['',f'Fresh scoring consumed {secs/3600:.2f} worker-hours.']
    else:
        lines+=['','Independent confirmation withheld until the entire locked panel is verified.']
    save(LOCAL/'panel-check.json',anchors,replace=True)
    write(LOCAL/'LATEST.md','\n'.join(lines)+'\n')


if __name__=='__main__':
    out=root()
    render(out,max(a for a in GRID if (out/'rungs'/f'{a}.json').is_file()),
           (out/'verdict.json').is_file() and (out/'interactions.json').is_file())
