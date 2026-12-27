"""Read committed receipts only. The independent panel stays hidden until all jobs finish."""
from collections import Counter,defaultdict
from datetime import datetime
from pathlib import Path
import csv
import io
import json
import os
import shutil
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from hpo.design import TZ,PACKAGE
from tier1.common import save,safe_write,read,sha,stamp
from fixed_race.report import metric,ci
from .data import LOCAL,root,rows,receipt,DIA,CORE,SEEDS,TIERS
from .screen import gaps
from .demo import page
from .selection import split,point

COLORS=['#087c94','#d04b21','#7e4bc2','#54731c','#a47112','#27395b']
plt.rcParams.update({'font.size':11,'axes.spines.right':False,'axes.spines.top':False,
     'axes.titleweight':'bold','axes.titlecolor':'#122846','axes.labelcolor':'#27395b',
     'figure.facecolor':'white','axes.facecolor':'#f3f7fc','axes.grid':True,'grid.color':'white',
     'grid.linewidth':1.5,'axes.axisbelow':True,'lines.linewidth':2})


def write(path,s):
    safe_write(path,lambda f:f.write(s.encode()),replace=True)


def csvfile(p,items):
    if not items:
        return
    stream=io.StringIO()
    w=csv.DictWriter(stream,fieldnames=list(items[0]))
    w.writeheader()
    w.writerows(items)
    write(p,stream.getvalue())


def plot(fig,name):
    fig.tight_layout()
    safe_write(LOCAL/name,lambda f:fig.savefig(f,dpi=145,bbox_inches='tight',format='png'),replace=True)
    plt.close(fig)


def spacing_report(out):
    route=read(out/'route.json')
    fig,axes=plt.subplots(1,2,figsize=(13,4.8))
    summary=[]
    cells=[]
    for i,color in zip(DIA,COLORS):
        data=[r for b in range(route['blocks']) for r in gaps(out,i,b,1)]
        ref={r['key']:r for r in data if not r['offsets'][0]}
        x=sorted({r['offsets'][0] for r in data})
        metrics=[]
        for offset in x:
            group=[r for r in data if r['offsets'][0]==offset]
            pairs=[r for r in group if r['finish'] and ref[r['key']]['finish']]
            m=metric(group)
            change=[int(r['finish'])-int(ref[r['key']]['finish']) for r in group]
            summary.append(dict(policy=i,shift=offset,n=m['n'],finish=m['finishes'],speed=m['pace'],
                completion_ci=ci([int(r['finish']) for r in group]),paired_change_ci=ci(change),
                joint=len(pairs),paired_speed_change=float(np.mean([24/r['time']-24/ref[r['key']]['time']
                     for r in pairs])) if pairs else None))
            metrics.append(m)
        for ax,k in zip(axes,['rate','pace']):
            ax.plot(x,[z[k] for z in metrics],'.-',color=color,label=i,ms=9)
        for n in (1,2):
            full=[r for b in range(route['blocks']) for r in gaps(out,i,b,n)]
            for r in full:
                for j in (1,4)[:n]:
                    bar=r['bars'][j]
                    cells.append(dict(policy=i,variant=r['variant'],reset=r['key'],length=n*24,
                      shift1=r['offsets'][0],shift2=r['offsets'][1] if n==2 else '',bar=j+1,
                      finish=int(r['finish']),time=r['time'],prefix=r['prefix'],failure=r['failure'],
                      metres=r['metres'],first_contact=min((b['bar'] for b in r['bars'] if b['hit']>=0),
                         key=lambda k:r['bars'][k-1]['hit'],default=None),fall_tick=r['fall_tick'],
                      takeoff=bar['takeoff'],landing=bar['landing'],margin=bar['margin'],
                      **{v:(bar['approach'] or {}).get(v) for v in ['vx','vz','pitch']}))
    for ax in axes:
        ax.set_xlabel('Middle hurdle shift (m)    ← earlier     later →')
    axes[0].set(title='24 m   /   Legal finishes',ylabel='Fraction of all starts',ylim=(-.04,1.06))
    axes[1].set(title='24 m   /   Pace among finishers',ylabel='Course speed (m/s)')
    axes[0].legend(fontsize=8,ncol=2)
    fig.suptitle('The missing stride   •   Paired spacing diagnostic',weight='bold',fontsize=15)
    plot(fig,'spacing.png')
    csvfile(LOCAL/'spacing.csv',summary)
    csvfile(LOCAL/'approach.csv',cells)
    fig,axes=plt.subplots(1,5,figsize=(14,3.6))
    vals=(-1.25,0,1.25)
    for ax,i in zip(axes,DIA):
        m=[[np.mean([q['finish'] for q in cells if q['policy']==i and q['bar']==5
                and q['shift1']==x and q['shift2']==y]) for x in vals] for y in vals]
        ax.grid(False)
        ax.imshow(m,cmap='Blues',origin='lower',vmin=0,vmax=1)
        ax.set(xticks=range(3),xticklabels=vals,yticks=range(3),yticklabels=vals,title=i)
        for y,row in enumerate(m):
            for x,v in enumerate(row):
                ax.text(x,y,f'{v:.0%}',color='white' if v>.57 else '#123458',ha='center',va='center')
    axes[0].set_ylabel('Second shift (m)')
    fig.supxlabel('First shift (m)')
    fig.suptitle('48 m   /   Completion when both modules vary',weight='bold')
    plot(fig,'modules.png')


def inventory_table(out):
    records=read(out/'screen.json')['records']
    for name in ('intake','final-intake','shortlist'):
        if (out/f'{name}.json').exists():
            records.update(read(out/f'{name}.json')['records'])
    for p in (out/'training').glob('*/*/policy-*.json'):
        age=read(p)['age']
        ident=f'{p.parents[1].name}-{p.parent.name}-{age}'
        records.setdefault(ident,dict(name=ident,experiment=p.parents[1].name,seed=p.parent.name,
                                     age=age,checksum=read(p)['sha']))
    return records


def transfer_rows(out,athletes):
    # The post-lock probe only scheduled block zero. Keep sample size n distinct.
    transfer=[]
    for i in athletes:
        for n in (1,2):
            if not all(receipt(out,f'gap0-{k}',n,i).exists() for k in range(24)):
                continue
            by_offset=defaultdict(list)
            for sample in gaps(out,i,0,n):
                by_offset[str(sample['offsets'])].append(sample)
            for offset,items in by_offset.items():
                transfer.append(dict(id=i,modules=n,shifts=offset,**metric(items)))
    return transfer


def quarantine(out):
    errors=list((out/'errors').glob('*/3.json'))
    resolved=sum(Path(read(e)['target']).is_file() for e in errors)
    return f'Quarantined jobs · {len(errors)-resolved} unresolved · {resolved} recovered'


def report(out):
    LOCAL.mkdir(exist_ok=True)
    now=datetime.now(TZ)
    records=inventory_table(out)
    if (out/'route.json').exists() and not (LOCAL/'modules.png').exists():
        spacing_report(out)
    if not (LOCAL/'race.html').exists():
        html=page(out)
        if html:
            write(LOCAL/'race.html',html)
    extension=out/'diagnostic-extension.json'
    if extension.exists() and not (LOCAL/'transfer.csv').exists():
        csvfile(LOCAL/'transfer.csv',transfer_rows(out,read(extension)['athletes']))
    data=[]
    if (LOCAL/'metrics-cache.json').exists():
        cache=read(LOCAL/'metrics-cache.json')
    else:
        cache={}
    totals=Counter()
    reports={}
    for stage in ['dev','validation']:
        table=reports[stage]={}
        for n in (1,2):
            for p in (out/'races'/stage/str(n)).glob('*.json'):
                i=p.stem
                code=str(p.relative_to(out))
                if code not in cache:
                    packet=read(p)
                    cases=packet['rows']
                    cache[code]=dict(stats={t:metric(split(cases,t)) for t in TIERS},
                        checksum=packet['checkpoint'],raw=sha(p),worker_s=packet['worker_seconds'],
                        reused=bool(packet['source']),n=len(cases))
                item=cache[code]
                totals['reused' if item['reused'] else 'new']+=item['n']
                totals['eval_s']+=item['worker_s']
                table.setdefault(i,{})[str(n)]=item['stats']
    save(LOCAL/'metrics-cache.json',cache,replace=True)
    verdict=read(out/'verdict.json') if (out/'verdict.json').exists() else None
    if verdict:
        reports['confirmed']=verdict['metrics']
    for stage,table in reports.items():
        for i,m in table.items():
            r=records.get(i,{})
            for n,tiers in m.items():
                code=f'races/{stage}/{n}/{i}.json'
                for t,q in tiers.items():
                    data.append(dict(stage=stage,id=i,name=r.get('name',i),sha=r.get('checksum'),
                         raw_sha=cache.get(code,{}).get('raw','see confirmed-receipts.json'),
                         seed=r.get('seed'),age=r.get('age'),distance=int(n)*24,tier=t,**{k:q.get(k)
                         for k in ('n','finishes','rate','pace','progress','lower_progress','failures',
                                   'completion_ci','speed_ci')}))
    csvfile(LOCAL/'results.csv',data)
    stage='confirmed' if verdict else 'validation'
    table=reports[stage]
    selected=['Living','Fast','Living2','Mix2','Geometry','Grad']
    if verdict and verdict['primary'] not in selected:
        selected[-1]=verdict['primary']
    fig,axes=plt.subplots(2,2,figsize=(13,8.4))
    for row,t in enumerate(['ordinary','hard']):
        for col,n in enumerate(['1','2']):
            ax=axes[row,col]
            pts={i:point(m[n],t) for i,m in table.items() if n in m and m[n][t]['pace'] is not None}
            ax.scatter([s for f,s in pts.values()],[f for f,s in pts.values()],s=18,c='#91a2b9')
            front=[]
            for f,s in sorted(pts.values(),key=lambda p:(-p[1],-p[0])):
                if not front or f>front[-1][1]:
                    front.append((s,f))
            if front:
                ax.plot(*zip(*front),color='#7689a0',lw=1,ls='--')
            for k,(i,color) in enumerate(zip(selected,COLORS)):
                if i not in pts:
                    continue
                f,s=pts[i]
                if verdict:
                    stats=table[i][n][t]
                    lo,hi=stats['completion_ci']
                    a,b=stats['speed_ci']
                    ax.plot([s,s],[lo,hi],color=color,alpha=.65)
                    ax.plot([a,b],[f,f],color=color,alpha=.65)
                ax.scatter(s,f,color=color,s=85,label=i,marker=['s','o','X','D','^','v'][k],zorder=4)
            ax.set(title=f'{int(n)*24} m    /    {t}',xlabel='Mean speed of finishers (m/s)',ylabel='Completion')
            if not col and not row and pts:
                ax.legend(fontsize=8,ncol=2)
    fig.suptitle(f'Robustness and speed   •   {stage}   /   matched courses',weight='bold',fontsize=15)
    plot(fig,'frontiers.png')
    training=[]
    for p in sorted((out/'training').glob('*/*/progress.json')):
        d=read(p)
        costs=[read(v) for v in p.parent.glob('cost-*.json')]
        training.append(dict(arm=p.parents[1].name,seed=p.parent.name,decisions=d['age'],
            completed_worker_s=sum(c['seconds'] for c in costs),last_segment_per_s=d['increment']/max(.01,d['seconds'])))
    csvfile(LOCAL/'training.csv',training)
    curves=[v for v in data if v['stage']=='dev' and records.get(v['id'],{}).get('experiment')]
    if curves:
        fig,axes=plt.subplots(2,2,figsize=(13,8))
        for row,k in enumerate(('rate','pace')):
            for j,n in enumerate((24,48)):
                ax=axes[row,j]
                for arm,color in zip(('B','C','A'),COLORS):
                    for t,ls in [('ordinary','-'),('hard','--')]:
                        z=defaultdict(list)
                        for v in curves:
                            if v['distance']==n and v['tier']==t and v['id'].startswith(f'Fast-{arm}-speed0.1-gae0.995-kl0-') and v[k] is not None:
                                z[v['age']].append(v[k])
                        pairs=[(age/1e6,np.mean(z[age])) for age in sorted(z) if len(z[age])==3]
                        if pairs:
                            ax.plot(*zip(*pairs),marker='o',color=color,ls=ls,label=f'{arm} / {t}')
                ax.set(title=f'{n} m   /   '+('Completion' if k=='rate' else 'Finisher speed (m/s)'),
                       xlabel='Additional decisions (million)')
                if ax.lines and not j and not row:
                    ax.legend(fontsize=8)
        fig.suptitle('Matched practice   •   three-seed development means',weight='bold')
        plot(fig,'learning.png')
    active=read(LOCAL/'active.json') if (LOCAL/'active.json').exists() else {}
    diagnostics=list((out/'races').glob('gap*/*/*.json'))
    diag=sum(len(read(p)['rows']) for p in diagnostics)
    lines=['# Final robustness campaign',now.isoformat(timespec='minutes'),
       f"Last dispatch {active.get('stage')} · {active.get('completed')} completed, {active.get('remaining')} remaining at {active.get('at')}",
       f"{diag:,} separate diagnostic races. Screen and validation races · {totals['new']:,} new, {totals['reused']:,} reused, {totals['eval_s']/3600:.2f} worker hours incl. verified imports.",
       f"Training · {sum(v['decisions'] for v in training):,} decisions across {len(training)} careers.",
       f"Free GiB · Linux {shutil.disk_usage('/').free/2**30:.1f} · shared {shutil.disk_usage(out).free/2**30:.1f}",
       quarantine(out),
       'Diagnostic units are matched starts. Confirmation uses fresh panels. Learning effects use paired training seeds.',
       f'## {stage.title()} · finishes / mean successful speed (m/s)',
       '| Athlete | 24 m ordinary | 24 m hard | 48 m ordinary | 48 m hard |',
       '|---|---|---|---|---|']
    for i in dict.fromkeys(selected+list(CORE)+['Mix1','Mix3']):
        if i in table and len(table[i])==2:
            cells=[table[i][n][t] for n in ('1','2') for t in ('ordinary','hard')]
            lines.append(f'| {i} | '+' | '.join(f"{q['finishes']}/{q['n']} · {q['pace']:.2f}" if q['pace'] else '0 · —' for q in cells)+' |')
    if (out/'examples.json').exists():
        lines+=['','## Observation correction · development only','',
                '| Policy | Old 24 m | Repaired 24 m | Old 48 m | Repaired 48 m |',
                '|---|---|---|---|---|']
        old={'Ramp':[0,0],'Original':[8,1],'Preview':[3,1],'Full':[8,3],'Living':[19,16]}
        for who,(s,l) in read(out/'examples.json').items():
            lines.append(f'| {who} | {old[who][0]}/24 | {s}/24 | {old[who][1]}/24 | {l}/24 |')
    if verdict:
        i=verdict['primary']
        lines.extend(['## Fresh confirmation',f"Principal comparison of {i} with Living",
                      'Overall champions meeting all safeguards · '+str([k for k,z in verdict['claims'].items() if z['overall']])])
        for n,q in verdict['principal'].items():
            v=q['ordinary']
            lines.append(f"{int(n)*24} m · completion Δ {v['finish_change']:+.3f} CI {v['finish_ci']} · speed Δ {v['pace_change']} CI {v['pace_ci']} · {v['joint']} joint · practical {q['practical']} · hard regression {q['hard_warning']}")
        csvfile(LOCAL/'claims.csv',[dict(id=i,**c) for i,c in verdict['claims'].items()])
        csvfile(LOCAL/'comparisons.csv',[dict(athlete=i,reference=j,distance=int(n)*24,tier=t,**z[t])
             for i,refs in verdict['pairs'].items() for j,ns in refs.items() for n,z in ns.items() for t in TIERS])
        csvfile(LOCAL/'paired-seeds.csv',[dict(contrast=k,distance=int(n)*24,tier=t,**z[t])
             for k,ns in verdict['paired_training_seeds'].items() for n,z in ns.items() for t in TIERS])
        lines+=['','## Decision register','',
            '| Candidate | Parent | Practical gain at both | Observed frontier extension 24 / 48 | Overall |',
            '|---|---|---|---|---|']
        for k,c in verdict['claims'].items():
            lines.append(f"| {k} | {c['parent'] or '—'} | {c['parent_gain']} | {list(c['observed_extension'].values())} | {c['overall']} |")
        lines+=['','See paired-seeds.csv for the matched endpoint. Three seeds share a parent. Athlete results do not establish method superiority.']
    else:
        lines+=['## Preliminary only','No independent superiority claim before the complete locked confirmation.']
    for file in ('secondary-error.json','probe-error.json','replay-error.json'):
        if (out/file).exists():
            lines.append('Check '+file)
    lines+=['','[Spacing](spacing.png) · [Two modules](modules.png) · [Frontiers](frontiers.png) · [All metrics](results.csv)']
    for file in ('race.html','learning.png','training.csv','claims.csv','comparisons.csv','paired-seeds.csv','transfer.csv'):
        if (LOCAL/file).exists():
            lines.append(f'[{file}]({file})')
    write(LOCAL/'LATEST.md','\n\n'.join(lines[:7])+'\n\n'+'\n'.join(lines[7:])+'\n')
    for key,when in [('dec27-noon',PACKAGE),('dec28-noon',PACKAGE+86400)]:
        if time.time()>=when and not (LOCAL/key).exists():
            dest=LOCAL/('.'+key)
            dest.mkdir(exist_ok=True)
            for f in LOCAL.iterdir():
                if f.name=='LATEST.md' or f.suffix in ('.png','.csv','.html'):
                    shutil.copy2(f,dest/f.name)
            dest.rename(LOCAL/key)


if __name__=='__main__':
    report(root())
