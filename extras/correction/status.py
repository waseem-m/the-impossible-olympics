"""Low-cost ETA and escalation. Read task metadata, never live evaluation outcomes."""
from datetime import datetime
from zoneinfo import ZoneInfo
from statistics import median
import time,os,shutil,sqlite3,json
from .provenance import LOCAL,OUT,CLOSE,TRAIN_END
from .contracts import STUDIES,FIRST,START,END,GRID,SEEDS,branch,REFS,crit
from .inventory import read,PREVIOUS,prior_run,tier_root
from .ledger import atomic
TZ=ZoneInfo('Asia/Jerusalem')
def fmt(t):return datetime.fromtimestamp(t,TZ).strftime('%b %d %H:%M')
def when(day,h):return datetime(2026,12,day,h,tzinfo=TZ).timestamp()
def file(path,default=None):return read(path) if path.exists() else default
def latest(p):
    if (p/'done.json').exists():return read(p/'done.json').get('decisions',0)
    return max([0]+[int(g.stem) for g in (p/'recover').glob('*.json') if g.stem.isdigit()])
def write(p,s):
    tmp=p.with_suffix('.pending')
    tmp.write_text(s)
    tmp.replace(p)
def run():
    now=time.time()
    if now>CLOSE+600 and (LOCAL/'close-window.json').exists():return
    from . import guard
    review=guard.tick()
    b=read(OUT/'lineage.json')
    started=read(OUT/'protocol.json')['at']
    grant=read(LOCAL/'grant.json')
    conn=sqlite3.connect('file:'+str(LOCAL/'work.sqlite')+'?mode=ro',uri=True)
    conn.row_factory=sqlite3.Row
    t={r['id']:dict(r) for r in conn.execute('select id,status,kind,t,finish,training,failures from task')}
    done={k for k,q in t.items() if q['status']=='done'}
    failures=[k for k,q in t.items() if q['status']=='blocked']
    ready=grant['healthy'] and now-grant['at']<120 and not (LOCAL/'hold').exists()
    audit_times={k:v for k,v in conn.execute("SELECT t.id,sum(coalesce(a.finish,?)-a.start) FROM task t LEFT JOIN attempt a ON t.id=a.id WHERE kind='audit41' GROUP BY t.id",(now,))}
    times={k:v for k,v in conn.execute('select t.kind,sum(coalesce(a.finish,?)-a.start) from attempt a join task t on t.id=a.id where a.start>=? group by t.kind',(now,started))}
    conn.close()
    common=OUT/'common'
    prog={};rates={};ages={}
    def observe(i,p):
        q=file(p/'progress.json',{})
        if q.get('seconds',0)>40 and q.get('increment',0)>0:rates[i]=q['increment']/q['seconds']
        ages[i]=q.get('age',0)
    for k,r in b['runs'].items():observe(k,prior_run(k))
    for stage in STUDIES:
        for g,s,grid in branch(stage):
            observe(f'{g}/{s}',common/'training'/g/str(s))
    rate=median(rates.values()) if rates else 1080
    rate=max(1,rate)
    lower=max(1,sorted(rates.values())[len(rates)//4]) if rates else rate*.88
    prior=sum(v['ages'][-1] for v in b['runs'].values())
    prog['upstream']=(sum(min(ages[k],r['ages'][-1]) for k,r in b['runs'].items()),prior)
    tier=sum(latest(tier_root()/'motor'/i) for i in b['tier'])
    prog['living']=(tier,len(b['tier'])*98304)
    access=0;access_max=0
    for k,v in b['access'].items():
        stride=2048 if k=='academy-access' else 4096
        access_max+=v['rows']*v['ages'][-1]*stride
        for p in prior_run('access/'+k).glob('*/*-*'):
            if p.is_dir():access+=v['ages'][-1]*stride if (p/'done.json').exists() else latest(p)
    prog['reset']=(access,access_max)
    ext=file(common/'extension.json',{}).get('extend',[])
    compare={}
    for st in STUDIES:
        total=made=slow=0
        for part in ([st,'I-depth'] if st=='I' else [st]):
            for g,s,grid in branch(part,ext):
                base=START if grid[0]>START else 0
                inc=grid[-1]-base
                left=max(0,grid[-1]-max(base,ages[g+'/'+str(s)]))
                total+=inc;made+=inc-left;slow=max(slow,left)
        compare[st]=slow
        prog[st]=(made,total)
    assert sum(q[1] for q in prog.values())==b['summary']['decisions']
    # Estimate from measured durations of verified groups. Update the actual counts as rosters seal.
    timings={}
    def duration(kind,initial):
        ds=[q['finish']-q['t'] for q in t.values() if q['kind']==kind and q['status']=='done']
        timings[kind]=median(ds[-128:]) if len(ds)>=8 else initial
        return timings[kind]
    def count(kind):return sum(t[k]['kind']==kind for k in done)
    validation=len(file(common/'validation.json',[])) or 500
    pool=len(file(common/'archive.json',[])) or 1765
    leftdev=pool-count('screen')
    leftval=max(0,validation-168-count('validate'))
    checks=leftdev*duration('screen',73)+leftval*duration('validate',185)
    per=duration('measure',272)
    confirm=duration('confirm',195)
    earlier=0;episodes=0
    for family,initial in [('legacy-finals',5904),('earlier',104536)]:
        groups=file(OUT/'native'/f'{family}.json',{}).get('design',{})
        if not groups:
            earlier+=initial*(.25 if family=='earlier' else .39)
            episodes+=initial
            continue
        from .native_plan import signature
        seen=set()
        for q in groups.values():
            for v in q['entries'].values():
                i='native/'+signature(q,v)
                if i in seen or i in done or q['mode']=='sd' and q['split']=='dev':continue
                seen.add(i)
                episodes+=q['count'];earlier+=q['count']*(.9 if q.get('sport')=='running' else .41)
    for k,n in [('tier-score/',4704),('tier-layout',576)]:
        f=sum(i.startswith(k) for i in done)/(10 if k.endswith('/') else 1)
        episodes+=round(n*(1-f));earlier+=n*(1-f)*.43
    for version in ('v1','v2'):
        for split,n,estimate in [('dev',32,184),('validation',48,93),('independent',224,62 if version=='v1' else 124)]:
            prefix='events/'+version+'/'+split
            if prefix in done:continue
            active=[k for k in t if k.startswith(prefix+'/')]
            balances=sum(i not in done for i in active) if active else estimate
            episodes+=balances*n
            earlier+=balances*n*(.62 if version=='v2' else .46)
    slots=max(1,21-grant['visual'])
    working=max(1,slots-grant['critic_requested'])
    # Critic III forecasts are read-only. Its scoring bursts have priority over every v2 slot.
    remIII=[]
    if grant['critic_requested']:
        for p in (PREVIOUS['III']/'training').glob('*/*/progress.json'):
            r=read(p)
            remIII.append((END-r['age'])/max(1,r['increment']/r['seconds'] if r['seconds']>60 else rate))
    lost=(sum(remIII)+21*5400) if grant['critic_requested'] else 0
    if (PREVIOUS['III']/'complete.json').exists():lost=0
    running_age=max(0,max(START-ages['sd/living-randomized/'+k+'/'+str(s)] if a==START else a-ages['sd/living-randomized/'+k+'/'+str(s)] for k,s,a,_,_ in REFS.values()))
    if 'parents' in done:running_age=0
    eta={};critical={};costs={}
    for st,expected in zip(STUDIES,(64,100,140,178)):
        roster=file(OUT/'studies'/st/'confirmation-lock.json',{})
        nc=len(roster.get('records',{})) or expected
        nr=max(0,3*nc-sum(i.startswith('confirm/'+st+'/') for i in done))
        tasks={'measure/'+g+'-'+str(s)+'-'+str(a) for part in ([st,'I-depth'] if st=='I' else [st])
               for g,s,grid in branch(part,ext) for a in grid}
        nm=len(tasks-done)
        costs[st]=dict(measurements=nm,blocks=nr,sealed=bool(roster),worker_seconds=per*nm+nr*confirm)
        episodes+=nm*496+nr*352
    episodes+=144*leftdev+352*leftval
    # Do not count the historical coordinator's requested workers twice.
    # Forecast the test chain separately, with a lower bound at its dependency barrier.
    pending=0;guard_tail=0
    for job,elapsed in audit_times.items():
        if job in done:continue
        seconds=180
        if '/chain-' in job:
            directory=LOCAL/'r41'/('pipeline-'+job.rsplit('-',1)[-1])
            seconds=13200
            if (directory/'work.sqlite').exists():
                test=sqlite3.connect('file:'+str(directory/'work.sqlite')+'?mode=ro',uri=True)
                part=dict(test.execute("select kind,count(*) from task where status='done' group by kind"))
                test.close()
                # Minimum size from the two-age design, adjusted once confirmed durations arrive.
                per_block=20*(duration('confirm',195)/352.)
                seconds=8*(69-part.get('fit',0))+16*(69-part.get('measure',0))+per_block*max(0,3*220-part.get('confirm',0))+900
        pending+=seconds
        guard_tail=max(guard_tail,seconds)
    def forecast(speed,scale):
        cursor=0;carry=0;result={};hours=0
        for st in STUDIES:
            work=(prog[st][1]-prog[st][0])/speed
            if st=='Final':
                work+=sum((d-a)/speed for a,d in (prog['upstream'],prog['living']))
                work+=(checks+2400+pending)*scale+lost
            analysis=costs[st]['blocks']*confirm*scale
            finish=costs[st]['measurements']*per*scale
            hours+=(work+analysis+finish)/3600
            tail=((running_age if st=='Final' else 0)+compare[st])/speed
            # Longer-width run chains need their own full serial duration, then the fresh panels.
            if st=='Final' and not review.get('science'):tail=max(tail,guard_tail*scale)
            if st=='I' and not (common/'extension.json').exists():tail=max(tail,compare[st]/speed)
            stage=max((work+finish)/slots,tail+(per*scale if finish else 0))+analysis/slots
            if 'complete/'+st not in done:
                stage+=480*scale
                if st=='Final' and 'roster' not in done:stage+=1500*scale
            cursor+=stage
            carry+=max(0,stage*slots-work-analysis-finish)
            result[st]=now+cursor
        auxiliary=earlier*scale+(access_max-access)/speed
        hours+=auxiliary/3600
        result['all']=now+cursor+max(0,auxiliary-carry)/slots
        return result,hours
    eta,worker_h=forecast(rate,1)
    risk,_=forecast(lower,1.15)
    phase=('contingency' if now>=when(30,6) else 'protect confirmation' if now>=when(29,18) else 'normal')
    if review.get('matrix_error') or review.get('failure') or review.get('cost_error'):failures.append('admission evidence · see r41/status41.json')
    if not ready or failures:phase='attention required'
    if 'review/package' in done:phase='mandatory studies verified'
    if now>=CLOSE:phase='execution closed'
    for stage in STUDIES:
        if 'complete/'+stage in done:
            eta[stage]=risk[stage]=t['complete/'+stage]['finish']
    if 'review/package' in done:
        eta['all']=risk['all']=t['review/package']['finish']
    expected=sum(q[1] for q in prog.values())
    finished=sum(q[0] for q in prog.values())
    free=[round(shutil.disk_usage(p).free/(1<<30),2) for p in (LOCAL,'/mnt/shared')]
    snapshot=dict(review=review,at=now,elapsed=now-started,version=OUT.name,grant={k:grant[k] for k in ('critic_requested','visual','corrected','generic')},
        health=ready,free=free,phase=phase,blocked=failures,done=prog,decisions=finished,total=expected,
        learned_rivals_done=sum(k.startswith('tier/rival-') for k in done)*32768,
        completed_tasks=len(done),training_rates=[lower,rate],measurements=count('measure'),
        worker_seconds=times,estimate_remaining_scenarios=episodes,projected_worker_hours=worker_h,
        workload=costs,expected=eta,slower=risk,empirical_task_seconds=timings,
        risk_of_slip=eta['all']>when(30,0),safety_cutoffs=[TRAIN_END,CLOSE])
    atomic(LOCAL/'status.json',snapshot)
    lines=['# Corrected replication • '+fmt(now)+' Israel',phase+' • estimates conditional on healthy admission',
           ' / '.join(str(v)+' '+k for k,v in snapshot['grant'].items())+' • free Linux / shared GiB '+str(free),
           f'{finished:,} / {expected:,} committed motor decisions plus {snapshot["learned_rivals_done"]:,} / 98,304 rival decisions.',
           f'{count("measure")} / 510 complete points, {len(done)} successful tasks. Blocked {failures}.',
           f'{rate:,.0f} decisions/s per observed worker, lower quartile {lower:,.0f}. Roughly {episodes:,} evaluation races still budgeted.',
           f'{sum(times.values())/3600:.1f} worker hours spent. Projected remaining capacity demand including v1 reservation {worker_h:.1f} worker hours.',
           '| Block | Committed | Budget | Projected | Slower case |','|---|---:|---:|---|---|']
    for k,(n,m) in prog.items():
        lines+=[f'| {k} | {n:,} | {m:,} | '+(f'{fmt(eta[k])} | {fmt(risk[k])}' if k in eta else 'overlapping | —')+' |']
    lines+=['Projected all required blocks by '+fmt(eta['all'])+' • slower case '+fmt(risk['all'])+'.',
        'Forecast uses measured decision rates, live III reservations, development, validation and confirmation tasks and the longest serialized career in each stage. No future selections are assumed known.',
        'Escalate Dec 29 18:00 and Dec 30 06:00. Preserve matched blocks, drop optional work first. Training stops Dec 31 06:30 and scoring 08:30.']
    lines.extend(['','### Revision 4.1 admission',
       'Independent confirmation '+('enabled' if review.get('science') else 'held before claim')+
       '. Historical III '+('verified' if review.get('matrix') else 'pending')+
       '. Final export '+('checks passed, requires verified package' if review.get('delivery') else 'held')+'.',
       'Gates passed '+(', '.join(review.get('passed',[])) or 'pending')+'. Deferred jobs consume zero leases and attempts.',
       'Pending checks '+(', '.join(review.get('pending',[])) or 'see r41/status41.json')+'.'])
    write(LOCAL/'STATUS.md','\n\n'.join(lines[:6])+'\n\n'+'\n'.join(lines[6:])+'\n')
    with (LOCAL/'forecast.jsonl').open('a') as f:f.write(json.dumps(snapshot,separators=(',',':'))+'\n')
    for at,label in [(when(29,18),'contingency-1'),(when(30,6),'contingency-2'),
                     (when(30,18),'presentation'),(CLOSE,'close-window')]:
        if now>=at and not (LOCAL/(label+'.json')).exists():
            atomic(LOCAL/(label+'.json'),dict(status=snapshot,verified_studies=[
                k for k in STUDIES if 'complete/'+k in done],required_remaining={
                kind:sum(v['kind']==kind and i not in done for i,v in t.items())
                for kind in ('prior','access','measure','fit','confirm','event-race','native')}))
    if (failures or not ready) and now<CLOSE:
        alarm=LOCAL/'attention.json'
        if not alarm.exists() or read(alarm)['blocked']!=failures:
            atomic(alarm,dict(at=now,blocked=failures,healthy=ready))
            import subprocess
            if shutil.which('notify-send'):
                subprocess.run(['notify-send','Olympics correction needs attention',
                    'Check STATUS.md and attempt receipts in rl-correction-local.'],timeout=10,check=False)
    if 'review/package' in done and review.get('delivery'):
        from .closeout import maybe
        maybe(snapshot)

if __name__=='__main__':run()
