"""Descriptive v1 accounting, permanently separate from v2 routing and selection."""
from collections import defaultdict
from pathlib import Path
from .contracts import FIRST,GRID,ORIGINAL,SEEDS,RUNS,NEW,START,ADDED,final_quality,pick
from .inventory import F,HOME,PREVIOUS,OUT,read,check,checksum
from .ancestry import beat
from finish_line import data,selection
from critic_study import route
from functools import partial

def missing_cost():
    source=HOME/'rl-depth-local/transition21.json'
    interrupted=read(source)['states']
    totals=0;missing=[]
    for p,w,s in RUNS:
        base=PREVIOUS['II']/f'training/{p}-w{w}'/str(s)
        previous=START
        for age in ADDED:
            q=read(base/f'cost-{age}.json')
            check(q['age'],age,'historical budget')
            totals+=q['seconds']
            if q['from_age']!=previous:
                r=interrupted[str((base/'progress.json').relative_to(HOME))]
                check((r['started_age'],r['age'],r['increment']),(previous,q['from_age'],q['from_age']-previous),
                      'historical time gap')
                missing.append(dict(parent=p,width=w,seed=s,**r))
            previous=age
    return dict(transition=checksum(source),intervals=missing,missing_decisions=sum(r['increment'] for r in missing),
                endpoint_hours=totals/3600,recovered_hours=sum(r['seconds'] for r in missing)/3600)

def original_choices(stage):
    src=PREVIOUS[stage]
    grid=FIRST if stage in ('Final','I') else GRID
    names={};parents={}
    if stage=='Final':
        for g in ORIGINAL:
            for seed in SEEDS:
                k=f'{g}/{seed}'
                names[k]=sorted(f'{g}-{seed}-{age}' for age in grid)
                parents[k]=g.split('-')[0]
    else:
        for p,w,s in RUNS+(NEW if stage=='III' else ()):
            k=f'{p}-{w}-{s}';parents[k]=p
            names[k]=[f'{p}-w{w}-{s}-{a}' for a in grid]
    ids={x for values in names.values() for x in values}|set(parents.values())|({'Living'} if stage=='Final' else set())
    table=selection.stats(src,'validation',ids)
    check(set(table),ids,'historical grid')
    declared=None if stage=='Final' else read(src/'selection.json')['selected']
    choices={}
    for k,options in names.items():
        parent=parents[k]
        grade=partial(final_quality,table) if stage=='Final' else partial(route.quality,src,table,parent)
        q=pick(options,parent,grade)
        if declared is not None:check(q['registered'],declared[k],'registered v1 choice')
        if not q['eligible']:
            q['validation_change_to_fallback']={str(n):{
                t:selection.delta(*[selection.split(data.rows(src,'validation',n,i),t) for i in (parent,q['registered'])])
                for t in data.TIERS} for n in (1,2)}
        choices[k]=q
    return choices

def illustrate():
    from .provenance import semantics
    from .inventory import HOME
    from .ledger import atomic
    from .test_science import Regressions
    from tier1.obstacles import Track,card
    d=OUT/'reports';d.mkdir(exist_ok=True,parents=True)
    # Original input fixtures are not corrected scores. Exercise the real observation on each tick.
    trial=Regressions()
    trial.test_transient_fall_command_boundary_and_reward()
    trial.test_landing_clock()
    lane=Track('biped',card('spring')['cfg'])
    lane.begin(91,((6.,12),(13.,22),(20.,32)))
    obs=lane.sensor
    curves=[]
    for passed in (5900,6000,6250):
        points=[]
        for t in range(passed,passed+701,4):
            obs.t=min(t//4,1500)
            obs.data.time=t*.002
            obs.passages=[(0,passed)]
            value=obs.obs()[obs.core_width-4:obs.core_width-2]
            points.append(dict(t=t*.002,clock=obs.t,elapsed=(t-passed)*.002,fade=float(value[0]),signal=float(value[1])))
        curves.append(dict(passed=passed*.002,samples=points))
    costs=missing_cost()
    panels={}
    for stage in ['Final','I','II']:
        panels[stage]=original_choices(stage);beat()
    atomic(d/'historical-audit.json',dict(selection=panels,cost=costs,probes=curves,version=semantics(),
        development_fixture=dict(name='Fast-w64-209101-20447232',key=1744100005,terminal_tick=2565,terminal_action=642)))
    corrected=costs['endpoint_hours']+costs['recovered_hours']
    text="""<!doctype html><meta charset="utf-8"><title>After the clock stops • The Impossible Olympics</title>
<style>body{background:#09182e;color:#e6f1ff;margin:5% auto;max-width:1024px;font:20px/1.45 system-ui;padding:0 1em}h1{font-size:52px;line-height:1.05;margin:.3em 0}h2{margin:2em 0 .4em}strong{color:#63ecdf}svg{max-width:100%}text{fill:#fff;font:17px system-ui}a{color:#8accff}</style>
<strong>THE IMPOSSIBLE OLYMPICS &nbsp; / &nbsp; OBSERVATION REPAIR</strong>
<h1>The race continues after 12 seconds</h1>
<p>At 1,500 commands the public policy clock stops counting. The body keeps moving. The recovery signal below comes directly from the corrected 413-feature observation for three injected passage times.</p>
<svg viewBox="0 0 920 310"><path d="M55 24V238H885 M260 24V238" fill="none" stroke="#819bb5"/>
<text x="8" y="32">1</text><text x="8" y="241">0</text><text x="268" y="18">Clock saturates</text>"""
    for j,c in enumerate(curves):
        color=['#ff9c56','#63ecdf','#e1aaff'][j]
        points=' '.join(f"{260+(v['t']-12)*300:.2f},{238-201*v['fade']:.2f}" for v in c['samples'])
        text+=f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="4"/><text x="{55+j*285}" y="298" style="fill:{color}">Pass at {c["passed"]:.1f} s</text>'
    for v in (11.5,12,12.5,13,13.5,14):text+=f'<text x="{239+300*(v-12)}" y="262">{v:g} s</text>'
    text+="""
</svg><p>Fade stays at one for 0.75 s and reaches zero at 1.2 s. Each passage starts its own window. The public clock and number of inputs are unchanged.</p>
<h2>When does the race end?</h2>
<p>Fast Living, 64-wide critic, seed 209101, 20.45M decisions. Development start 1744100005 produces a brief disqualifying fall on both distances. Each command spans four physics ticks.</p>
<svg viewBox="0 0 920 162"><text x="20" y="30">Command 641</text><text x="310" y="30">Command 642</text>
<path d="M20 60H300" stroke="#819bb5" stroke-width="16"/><path d="M310 60H375" stroke="#ff9c56" stroke-width="16"/><path d="M385 60H590" stroke="#64758c" stroke-dasharray="7 6" stroke-width="5"/>
<circle cx="375" cy="60" r="11" fill="#fff"/><text x="309" y="98">Tick 2565</text><text x="610" y="63">No more commands</text>
<text x="20" y="145">Corrected training emits its terminal reward on command 642.</text></svg>
<p>The old loop could continue if the body recovered inside a control interval. Independent adjudication and the corrected training loop now agree on the first illegal tick. This is a development example, not a claim about population performance.</p>"""
    text+=f'<h2>Recovering the missing time</h2><p>Critic II recorded {costs["endpoint_hours"]:.3f} worker-hours in endpoint files. Reconciliation adds {costs["recovered_hours"]:.3f} worker-hours from {len(costs["intervals"])} interrupted increments. Total <strong>{corrected:.3f} worker-hours</strong>.</p>'
    text+='<a href="historical-audit.json">Inspection data and historical eligibility</a>'
    (d/'timing.html').write_text(text)
    return dict(cost_hours=corrected,eligible_failures={k:[i for i,q in ids.items() if not q['eligible']] for k,ids in panels.items()},
                sha=checksum(d/'historical-audit.json'))
