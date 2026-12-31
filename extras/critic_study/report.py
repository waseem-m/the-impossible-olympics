"""Refreshable, read-only view of completed rungs and the sealed verdict."""
from collections import defaultdict
from datetime import datetime
from io import StringIO
import csv
import json
from statistics import mean

import numpy as np
from finish_line.data import rows, TIERS
from finish_line.selection import delta, split
from fixed_race.report import metric
from hpo.design import TZ
from tier1.common import read, safe_write
from .core import (AGES, END, LOCAL, BLOCKS, jobs_for, folder, label, root)


def write(name, text):
    safe_write(LOCAL/name,lambda f:f.write(text.encode()),replace=True)


def table(name, records):
    if records:
        raw = StringIO()
        writer = csv.DictWriter(raw, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
        write(name,raw.getvalue())


def gradients(path, age):
    # hpo.fit logs one pre-clip minibatch per PPO update. Norms include log_std.
    updates = {}
    for line in (path/'updates.jsonl').read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if age-64*4096 < row['age'] <= age:
            updates[row['age']] = row
    if not updates:
        return dict(logged=0,actor_grad=None,value_grad=None,clip_hit=None,actor_post_norm=None,
                    kl=None,value=None,action_clip=None,raw_sigma=None,clipped_ratio=None)
    a,c = np.array([x['grad'] for x in updates.values()]).T
    norm = np.hypot(a,c)
    return dict(logged=len(a),actor_grad=np.median(a),value_grad=np.median(c),
                clip_hit=np.mean(norm>.5),actor_post_norm=np.mean(a*np.minimum(1.,.5/(norm+1e-6))),
                **{k:mean(x[k] for x in updates.values())
                   for k in ('kl','value','action_clip','raw_sigma','clipped_ratio')})


def curves(out, *, grid=(*AGES,2*END), locate=folder, imported=None):
    course, probes, cost = [], [], []
    ages = [a for a in grid if (out/'rungs'/f'{a}.json').exists()]
    for p in BLOCKS:
        for _,w,s in jobs_for(p):
            for age in ages:
                i = label(p,w,s,age)
                target = out/'diagnostics'/f'{i}.json'
                if not target.exists():
                    continue
                path = locate(out,p,w,s,age)
                rec = read(target)
                base = dict(id=i,parent=p,width=w,seed=s,age=age)
                probes.append(dict(base,**gradients(path,age),
                    **{k:rec[k] for k in ('rmse','bias','explained_variance','actor_delta_l2')},
                    **{phase:rec['phases'].get(phase,{}).get('rmse')
                       for phase in ('approach','crossing','landing','other')}))
                job = read(path/f'cost-{age}.json')
                cost.append(dict(base,reused=(w==64 and age<=END) if imported is None else age<=imported,decisions=age-max(
                    [a for a in grid if a<age],default=0),worker_s=job['seconds'],
                    calibration_s=rec['seconds'],policy=job['policy_sha'],state=rec['state']))
                for n in (1,2):
                    xs = rows(out,'dev',n,i)
                    vs = [rows(out,'dev',n,j) for j in (p,label(p,64,s,age))]
                    for tier in TIERS:
                        v = split(xs,tier)
                        d,b = [delta(v,split(r,tier)) for r in vs]
                        course.append(dict(base,distance=24*n,tier=tier,**metric(v),
                            parent_delta=d['f'],parent_joint=d['joint'],parent_speed=d['speed'],
                            control_delta=b['f'],control_joint=b['joint'],control_speed=b['speed']))
    return course, probes, cost


def longitudinal(course):
    groups = defaultdict(list)
    for r in course:
        groups[r['parent'],r['width'],r['seed'],r['distance'],r['tier']].append(r)
    for key,items in groups.items():
        previous = items[0]['rate']-items[0]['parent_delta']
        area, age, peak = 0., 0, previous
        for r in sorted(items,key=lambda x:x['age']):
            area += (r['age']-age)*(previous+r['rate'])/2
            r['completion_auc'] = area/r['age']
            r['loss_from_peak'] = max(0.,peak-r['rate'])
            r['change_since_previous'] = r['rate']-previous
            previous,age,peak = r['rate'],r['age'],max(peak,r['rate'])


def pct(x):
    return '—' if x is None else f'{100*x:+.1f}'


def describe(q):
    return (f"{pct(q['finish'])} pp / {pct(q['paired_speed'])}% (n={q['jointly']})"
            f" · hard {pct(q['hard'])} pp / {pct(q['hard_speed'])}%")


def results(out,v,lines):
    lines += ['','## Fresh matched races','',
              'Each cell reports completion change, joint-finisher speed change and ordinary joint count, then hard changes. Full intervals and failure counts are in the verdict.',
              '', '| Contrast | Seed | Distance | vs matched 64 | vs parent |',
              '|---|---|---|---|---|']
    pair_rows = []
    for group in sorted(v['groups'],key=lambda x:(x!=v['primary'],x)):
        for row in v['groups'][group]['paired_seeds']:
            for n in ('1','2'):
                a,b = row['vs_control'][n],row['vs_parent'][n]
                lines.append(f"|{group}|{row['seed']}|{24*int(n)} m|{describe(a)}|{describe(b)}|")
                pair_rows.append(dict(group=group,seed=row['seed'],distance=24*int(n),
                    treatment=row['treatment'],control=row['control'],parent=row['parent'],
                    **{k+'_'+metric:value for k in ('vs_control','vs_parent','control_vs_parent')
                       for metric,value in row[k][n].items()}))
    table('paired.csv',pair_rows)
    lines += ['', '## Interpretation', '']
    for n in ('1','2'):
        m = v['groups'][v['primary']]['seed_means'][n]
        lines.append(f"- Fixed Mix2 128 vs 64 at {24*int(n)} m, mean over three seeds: "
                     f"{pct(m['finish']['mean'])} pp ordinary, {pct(m['paired_speed']['mean'])}% paired speed, "
                     f"{pct(m['hard']['mean'])} pp hard.")
    lines.extend(['','### Best validation nominees, each chosen from 21 opportunities',''])
    for key,pick in v['deployments'].items():
        lines.append(f"- {pick['candidate']} vs {pick['best64']} — "+
                     ' · '.join(f"{24*int(n)} m {describe(q)}" for n,q in pick['contrast'].items()))
    lines.append('')
    gains = [i for i,r in v['claims'].items() if r['parent_gain']]
    rescue = [i for i,r in v['claims'].items() if r['beats_control'] and not r['parent_gain']]
    champs = [i for i,r in v['claims'].items() if r['champion']]
    for title,items in [('Supported gains over frozen parents',gains),
                        ('Supported control wins without a demonstrated parent gain',rescue),
                        ('Overall champions among locked competitors',champs)]:
        lines.append('- '+title+' — '+(', '.join(items) or 'none established'))
    for n in ('1','2'):
        frontier = [i for i,r in v['claims'].items() if r['frontier'][n]['observed_extension']]
        lines.append(f"- Observed frontier additions at {24*int(n)} m — "+(', '.join(frontier) or 'none'))
    lines.append('A smaller decline relative to the frozen parent is preservation. Three paired continuation seeds share their parent lineage. Episode intervals do not establish replication across careers.')
    table('confirmation.csv',[dict(id=i,distance=int(n)*24,tier=t,**m) for i,data in v['metrics'].items()
                              for n,block in data.items() for t,m in block.items()])


def render(out):
    LOCAL.mkdir(exist_ok=True)
    course, probes, cost = curves(out)
    longitudinal(course)
    table('development.csv',course)
    table('critic.csv',probes)
    table('costs.csv',cost)
    new = [r for r in cost if not r['reused']]
    reg = read(out/'protocol.json')
    lines = ['# Critic capacity · Biped hurdles', '',datetime.now(TZ).isoformat(timespec='minutes'),
             '', f"Completed matched rungs contain {sum(q['decisions'] for q in new):,} new decisions and "
             f"{sum(q['worker_s'] for q in new)/3600:.2f} training worker-hours from cost receipts. "
             f"Value probes took {sum(q['calibration_s'] for q in cost)/3600:.2f} worker-hours.",
             f"Registered {reg['at']}. See active.json for unfinished work and costs.csv for hashes.",
             '', '## Development only', '',
             'Means over three paired continuation seeds. Speed here is conditional on finishing. AUC integrates completion from the frozen parent to the indicated age. Peak loss includes the parent.',
             '', '| Parent | Width | M | m | Tier | Finish | m/s | AUC | Peak loss | Last change |',
             '|---|---|---|---|---|---|---|---|---|---|']
    groups = defaultdict(list)
    for r in course:
        if r['tier']!='nominal':
            groups[r['parent'],r['width'],r['distance'],r['tier'],r['age']].append(r)
    for (p,w,d,t,age),items in sorted(groups.items()):
        if age < END//2 and any(x['age']>age for x in course):
            continue
        def average(k):
            return mean(q[k] for q in items if q[k] is not None)
        pace = f"{average('pace'):.2f}" if all(q['pace'] is not None for q in items) else '—'
        lines.append(f"|{p}|{w}|{age/1e6:.2f}|{d}|{t}|{average('rate'):.1%}|{pace}|"
                     f"{average('completion_auc'):.1%}|{average('loss_from_peak'):.1%}|"
                     f"{pct(average('change_since_previous'))} pp|")
    if (out/'extension.json').exists():
        lines.append('\nLocked extension — '+str(read(out/'extension.json')['extend'] or 'none'))
    v = None
    if (out/'verdict.json').exists():
        v = read(out/'verdict.json')
        results(out,v,lines)
        receipts = [read(p) for p in (out/'races').glob('*/*/*.json')]
        lines.append(f"\nEvaluation took {sum(r['worker_seconds'] for r in receipts)/3600:.2f} worker-hours, "
                     f"including {sum(len(r['rows']) for r in receipts if r.get('source')):,} imported races "
                     f"and {sum(len(r['rows']) for r in receipts if not r.get('source')):,} newly evaluated races.")
    else:
        lines.extend(['','Confirmation conclusions are withheld until all fresh receipts are verified.'])
    write('LATEST.md','\n'.join(lines)+'\n')
    if course:
        figures(course,probes,v)


def figures(course,probes,v, *, local=LOCAL, boundary=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
    colors = {64:'#53637b',128:'#006b94',256:'#ae4772'}
    def finish(fig,name):
        safe_write(local/(name+'.png'),lambda f:fig.savefig(f,format='png',dpi=175),replace=True)
        plt.close(fig)
    def lines(ax, records, key, title):
        groups = defaultdict(list)
        for r in records:
            if r[key] is not None:
                groups[r['width'],r['age']].append(r[key])
        for w in colors:
            xs = sorted(a for k,a in groups if k==w)
            if not xs:
                continue
            ys = [groups[w,a] for a in xs]
            x = np.array(xs)/1e6
            ax.plot(x,list(map(mean,ys)),marker='o',ms=4,c=colors[w],label=f'{w} × {w}')
            ax.fill_between(x,list(map(min,ys)),list(map(max,ys)),color=colors[w],alpha=.11)
        if boundary is not None:
            ax.axvline(boundary/1e6,ls='--',color='0.6',lw=1)
        ax.set_title(title)
        ax.grid(axis='y',alpha=.2)
        ax.set_xlabel('Million decisions')
    for k,title in [('rate','Completion fraction'),('pace','Finishing speed (m/s)')]:
        fig,axes = plt.subplots(3,4,figsize=(15,9),layout='constrained')
        for row,p in zip(axes,BLOCKS):
            for ax,(n,t) in zip(row,[(24,'ordinary'),(24,'hard'),(48,'ordinary'),(48,'hard')]):
                items = [x for x in course if x['parent']==p and x['distance']==n and x['tier']==t]
                lines(ax,items,k,f'{p} · {n} m · {t}')
                if k=='rate':
                    ax.set_ylim(0,1.04)
                    ax.axhline(items[0]['rate']-items[0]['parent_delta'],ls=':',color='black',lw=1)
        axes[0,0].legend(fontsize=8)
        fig.suptitle(f'{title}  /  Development · three-seed range'+(' · dotted frozen parent' if k=='rate' else ' · successful races only'))
        finish(fig,k)
    fig,axes = plt.subplots(3,4,figsize=(15,9),layout='constrained')
    for row,p in zip(axes,BLOCKS):
        for ax,(k,name) in zip(row,[('rmse','Return RMSE'),('explained_variance','Explained variance'),
                                   ('value','PPO value loss'),('actor_post_norm','Clipped actor gradient')]):
            lines(ax,[r for r in probes if r['parent']==p],k,f'{p} · {name}')
    axes[0,0].legend(fontsize=8)
    fig.suptitle('Critic learning  /  On-policy probes and optimizer logs · three-seed range')
    finish(fig,'critic')
    if v:
        fig,axes = plt.subplots(2,2,figsize=(13,9),layout='constrained')
        for row,t in zip(axes,('ordinary','hard')):
            for ax,n in zip(row,('1','2')):
                for i,data in v['metrics'].items():
                    x = data[n][t]
                    if x['pace'] is None:
                        continue
                    new = i not in v.get('references',[]) if boundary else i in v['claims']
                    c = colors[256] if new else colors[64]
                    ax.scatter(x['pace'],x['rate'],color=c,s=24)
                    ax.plot(x['speed_ci'],[x['rate']]*2,c=c,alpha=.22)
                    ax.plot([x['pace']]*2,x['completion_ci'],c=c,alpha=.22)
                if t=='ordinary':
                    for group,style in [('previous','--'),('frontier','-')]:
                        pts = sorted((v['metrics'][i][n][t]['pace'],v['metrics'][i][n][t]['rate'])
                                     for i in v[group][n])
                        if pts:
                            ax.plot(*zip(*pts),style,lw=1.4,label=group)
                    ax.legend()
                ax.set(title=f'{int(n)*24} m · {t}',xlabel='Finishing speed (m/s)',ylabel='Completion fraction')
        legend = 'Pink depth candidates · grey prior roster' if boundary else 'Pink wider critics · grey controls and references'
        fig.suptitle(f'Fresh matched races  /  {legend} · 95% scenario intervals')
        finish(fig,'frontier')


if __name__ == '__main__':
    render(root())
