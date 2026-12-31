"""Development curves and separate fresh evidence. No selection from test scores."""
from collections import defaultdict
from datetime import datetime
from statistics import mean
from io import StringIO
import csv

from critic_study import report as base, core
from finish_line.pool import tick
from hpo.design import TZ
from tier1.common import read, safe_write
from .design import START, END, GRID, LOCAL, MIX_B, locate, root


def write(name,content):
    safe_write(LOCAL/name,lambda f:f.write(content.encode()),replace=True)


def table(name,items):
    if items:
        s=StringIO()
        writer=csv.DictWriter(s,fieldnames=items[0].keys())
        writer.writeheader()
        writer.writerows(items)
        write(name,s.getvalue())


def show(x,scale=1):
    return '—' if x is None else f'{x*scale:+.3f}'


def final(out,v,lines):
    contrasts=list(read(out/'interactions.json').values())
    table('interactions.csv',contrasts)
    table('athletes.csv',[dict(id=i,distance=int(n)*24,tier=t,**m)
          for i,row in v['metrics'].items() for n,info in row.items() for t,m in info.items()])
    comparisons=[]
    for i,refs in v['pairs'].items():
        for j,result in refs.items():
            for n,info in result.items():
                for tier in ('ordinary','hard','nominal'):
                    comparisons.append(dict(candidate=i,reference=j,distance=int(n)*24,tier=tier,
                       strict_benchmark=info['strict'],practical_benchmark=info['practical'],
                       holm_ordinary=info.get('holm'),**info[tier]))
    table('paired.csv',comparisons)
    lines.extend(['','## Fresh confirmation · incremental gain over the 64-wide control','',
        'Change from 12.58M to 25.17M for each wider critic minus the matched change for width 64. '
        'Each row averages three continuation seeds. Positive values favor extra practice with a wider critic. '
        'Pace uses only scenarios with four legal finishes and requires at least 20 per seed.',
        '', '| Parent | Width | m | Tier | Δ completion (pp) | Positive seeds | Δ speed (m/s) |',
        '|---|---|---|---|---|---|---|'])
    grouped=defaultdict(list)
    for q in contrasts:
        if q['tier']!='nominal':
            grouped[q['parent'],q['width'],q['distance'],q['tier']].append(q)
    for (p,w,n,t),items in sorted(grouped.items()):
        assert len(items)==3
        rates=[q['completion'] for q in items]
        speeds=[q['speed'] for q in items]
        lines.append(f"|{p}|{w}|{n}|{t}|{show(mean(rates),100)}|{sum(x>0 for x in rates)}/3|"
                     f"{show(mean(speeds) if None not in speeds else None)}|")
    lines.extend(['','## Athlete comparisons','',
        'Every candidate faces the previous roster, including '+MIX_B+'. '
        'Paired speed is conditional on both finishing. See paired.csv for scenario intervals and guards.'])
    claims=v['claims']
    for title,ids in [
        ('Supported gains over frozen parents',[i for i,c in claims.items() if c['parent_gain']]),
        ('Supported wins over a matched control without a supported parent gain',
            [i for i,c in claims.items() if c['beats_control'] and not c['parent_gain']]),
        ('Supported wins over Mix2-B at both distances',[i for i,c in claims.items() if MIX_B in c['supported_wins']]),
        ('Overall champions among locked competitors',[i for i,c in claims.items() if c['champion']])]:
        lines.append('- '+title+' — '+(', '.join(ids) or 'none established'))
    for n in ('1','2'):
        joined=[i for i,c in claims.items() if c['frontier'][n]['observed_extension']]
        lines.append(f"- Observed frontier additions at {int(n)*24} m — "+(', '.join(joined) or 'none'))
    lines.extend(['','### Equally selected deployment nominees',''])
    for _,pair in v['deployments'].items():
        lines.append(f"- {pair['candidate']} vs {pair['best64']} — "+' · '.join(
            f'{int(n)*24} m {base.describe(q)}' for n,q in pair['contrast'].items()))
    lines.append('Individual policy intervals describe scenario variation. Three continuations per shared parent give limited evidence about the training method.')


def render(out):
    LOCAL.mkdir(exist_ok=True)
    course,probes,cost=base.curves(out,grid=GRID,locate=locate,imported=START)
    base.longitudinal(course)
    table('development.csv',course)
    table('critic.csv',probes)
    table('costs.csv',cost)
    new=[r for r in cost if not r['reused']]
    stage=max(r['age'] for r in course)
    proofs=[read(p) for p in (out/'preflight').glob('*/pass.json')]
    lines=['# Critic capacity II · exploratory follow-up','',datetime.now(TZ).isoformat(timespec='minutes'),'',
           f"Last matched age {stage:,}. New training decisions {sum(r['decisions'] for r in new):,} of 264,241,152. "
           f"Worker-hours on completed increments {sum(q['worker_s'] for q in new)/3600:.2f}, "
           f"value probes {sum(q['calibration_s'] for q in new)/3600:.2f}. "
           f"Separate recovery checks {sum(q['replay_decisions'] for q in proofs):,} decisions.",
           '', '## Development · both distances','',
           'Three-seed mean completion. Peak is the best mean completion on the common grid, with the first age breaking ties. '
           'Speed is the mean of seed-level finishing speeds. See development.csv for paired effects and losses from peak.',
           '', '| Parent | Width | m | Tier | 12.58M | Latest | Peak | Peak age (M) | Latest m/s |',
           '|---|---|---|---|---|---|---|---|---|']
    trends=defaultdict(lambda:defaultdict(list))
    for r in course:
        if r['tier']!='nominal':
            trends[r['parent'],r['width'],r['distance'],r['tier']][r['age']].append(r)
    for (p,w,n,t),series in sorted(trends.items()):
        values={a:mean(x['rate'] for x in xs) for a,xs in series.items()}
        peak=max(values,key=values.get)
        speeds=[q['pace'] for q in series[stage]]
        pace='—' if None in speeds else f'{mean(speeds):.2f}'
        lines.append(f'|{p}|{w}|{n}|{t}|{values[START]:.1%}|{values[stage]:.1%}|'
                     f'{values[peak]:.1%}|{peak/1e6:.2f}|{pace}|')
    v=None
    if (out/'interactions.json').exists():
        v=read(out/'verdict.json')
        v['references']=read(out/'confirmation-lock.json')['references']
        final(out,v,lines)
        count=0
        seconds=0.
        for t in ('dev','validation',*core.STAGES):
            for path in (out/'races'/t).glob('*/*.json'):
                if t not in core.STAGES and (path.stem in core.BLOCKS or int(path.stem.rsplit('-',1)[1])<=START):
                    continue
                rec=read(path)
                seconds+=rec['worker_seconds']
                count+=len(rec['rows'])
        lines.append(f'\nNew evaluation races {count:,} · {seconds/3600:.2f} worker-hours.')
    else:
        lines.append('\nFresh conclusions withheld until the entire locked panel is complete.')
    write('LATEST.md','\n'.join(lines)+'\n')
    tick()
    base.figures(course,probes,v,local=LOCAL,boundary=START)


if __name__=='__main__':
    render(root())
