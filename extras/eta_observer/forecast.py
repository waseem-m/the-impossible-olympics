"""Conditional milestones, counterfactual attribution, and sensitivity to workloads."""
import random
from math import ceil
from statistics import median

from . import accuracy, graph, parallel, signals
from .capacity import VERSION
from .follow import CHECKS, FREEZE, TRAIN, CLOSE, TALK, PACKAGE, PANEL, DIAG, PUBLISH, evidence

TRAINING = 'Remaining training'
GATES = {f'G{i}' for i in range(1,11)}
LABELS = {'review/package':PACKAGE, 'upstream':'Training prerequisites', 'reset':'Access training',
          **{'complete/'+s:name for s,name in graph.NAMES.items()},
          'training':TRAINING,'native':'Earlier comparisons'}
CONTROLS = ('rates','times','screen','validation','blocks','gap','route','slots')


def route_name(r):
    return f'{r[0]} · {r[1]} + 64' if r else 'No extension'


def allow(s, warnings):
    g, snap, gate, now = s['grant'], s['snap'], s['gates'], s['now']
    stale = [name for name,sensor,ttl in [('grant',g,120),('status',snap,600),('gate',gate,600)]
             if not 0 <= now-sensor['at'] < ttl]
    if stale:
        warnings.append('Stale input · '+', '.join(stale))
    blocked = snap['blocked']
    if blocked or s['offline'] or not g['healthy'] or not snap['health']:
        warnings.append('Hold, unavailable capacity or blocked work · '+', '.join(blocked[:3]))
    if signals.delivery(s):
        warnings.append('Verification permission unavailable. Completion cannot be projected safely.')
    for key in ('critic_requested','visual','corrected','generic','supplementary'):
        if not 0 <= g.get(key,0) <= 21:
            raise ValueError('Invalid grant')
    if g.get('generic') or g.get('generic_budget') and s['after'].get('concurrent'):
        warnings.append('Unexpected generic HPO activity. Capacity reconciliation required.')
    if sum(g.get(k,0) for k in ('corrected','visual','generic','supplementary','count'))>21:
        warnings.append('Occupancy exceeds 21. Waiting for a consistent grant.')
    slots = 21-g['critic_requested']-g['visual']
    use = g.get('usage',{})
    if use and (use.get('temperature',0)>=91 or (use.get('memory') or 0)<8*(1<<30)
                or use.get('shared',0)<25*(1<<30) or use.get('local',0)<21*(1<<30)):
        warnings.append('Resource pressure indicated in the grant. Forecast paused.')
    if slots <= 0 or (g['corrected']==0 and not (s.get('package_at') or s.get('package_receipt'))):
        warnings.append('No observed mandatory capacity. Waiting for a fresh grant.')
    return slots if not warnings else 0


def _occupancy(s, effects):
    """Keep matched aggregate windows and just the optional scheduling inputs."""
    if not effects:
        return {}
    load = dict(samples=[row for row in s['occupancy_samples'] if row[0] in effects])
    p = s.get('after', {})
    if p.get('concurrent') and not p['veto'] and not p['drain'] and not p.get('sample_issue'):
        keys = ('count', 'estimated_count', 'observed_active', 'reserve', 'panel_unit', 'panel_fit')
        load['panel'] = dict({k:p[k] for k in keys if k in p},
                             panel=dict(residual=p.get('panel', {}).get('residual')),
                             endpoint=dict(deadline=p.get('endpoint', {}).get('deadline')))
    return load


def _schedule(jobs, slots, now, load, *args, profile=False):
    """Rebuild optional occupancy from this trial's own protected schedule."""
    ends, cost = graph.run(jobs, slots, *args, profile=profile or bool(load))
    if not load:
        return ends, cost
    background = []
    if 'panel' in load:
        plan = parallel.project(load['panel'], now, ends['profile'], slots)
        background = plan.get('background', [])
    return graph.run(jobs, slots, *args, profile=profile,
                     occupancy=dict(samples=load['samples'], background=background))


def estimate(s):
    """Resample contiguous throughput windows with a common machine-wide slowdown.

    Return an envelope across routes, including explicit provisional work stress.
    No probability is assigned to any scientific decision.
    """
    routes = graph.ROUTES if s['route'] is None else (s['route'],)
    central = {}
    baseline = None
    trials = []
    rng = random.Random(20261228)
    effects = graph.load_effects(s.get('occupancy_samples', []))
    s['load_effects'] = list(effects)
    load = s['occupancy'] = _occupancy(s, effects)

    replay={}
    def simulate(jobs, *args):
        profile = baseline is None or bool(load)
        ends, cost = _schedule(jobs, s['slots'], s['now'], load, *args, profile=profile)
        if not profile and s['after'].get('concurrent'):
            replay[id(ends)] = (jobs, args)
        return ends, cost

    for route in routes:
        jobs = graph.build(s,route)
        ends,cost = simulate(jobs)
        if baseline is None:
            baseline = ends,cost
        central[route_name(route)] = s['now']+ends['review/package']
        trials.append(ends)
        original = jobs
        for i in range(4 if len(routes)>1 else 12):
            # Preserve observed covariance. Use fixed sensitivity bounds when samples are thin.
            rate = rng.choice(s['scatter'] or [1.,1.1,.9])
            service = rng.choice(s.get('service_samples') or [.9,1.,1.15])
            roster = 1.
            if i in (0,1):
                rate = min(.94, rate) if not i else max(1.1,rate)
                service,roster = ((.92,.8),(1.12,1.18))[i]
            jobs = graph.build(s,route,roster) if roster!=1. else original
            penalties = {'Recent training':rate,'Historical training':rate*(1.06 if i==1 else 1.)}
            times,_ = simulate(jobs,penalties,service,1.2 if i==1 else .95 if i==0 else 1.)
            trials.append(times)
    ends,cost = baseline
    def trace(trial):
        if id(trial) in replay:
            tasks,args=replay[id(trial)]
            return graph.run(tasks,s['slots'],*args,profile=True)[0]['profile']
        return trial.get('profile',[])
    s['profiles']=[ends['profile'],trace(min(trials,key=lambda x:x['review/package'])),
                   trace(max(trials,key=lambda x:x['review/package']))]
    s['train_15']=ends['train_15']
    bands = {k:[s['now']+e for e in (ends[k],min(r[k] for r in trials),max(r[k] for r in trials))]
             for k in (*LABELS, *('train/'+st for st in graph.STUDIES))}
    return bands,central,cost,ends['short_rate']


def attribute(s, previous, current):
    """Change one set of assumptions at a time on today's remaining graph."""
    if not previous or not previous.get('controls') or not current:
        return {}
    then = previous['stages'][0]['eta']
    if not then or previous['stages'][0]['state']=='complete':
        return {}
    old = previous['controls']
    base = dict(s,**old)
    # Price the current remaining work at the preceding issue's costs.
    # Reusing the previous elapsed time would treat service as repricing.
    current_checks=s.get('barriers',{})
    prior_checks=previous.get('barriers',{})
    # A restart or an evidence correction can increase remaining service.
    # Isolate that from the progress of jobs that genuinely advanced.
    initial={k:dict(prior_checks[k],elapsed=max(v['elapsed'],prior_checks[k]['elapsed']))
             for k,v in current_checks.items() if k in prior_checks}
    base['barriers']=initial
    # Already sealed blocks that disappeared are actual work completed.
    # A newly sealed roster remains a change in the estimated workload.
    base['blocks']={k:min(n,s['blocks'].get(k,n)) for k,n in old['blocks'].items()}
    if base['route'] is not None:
        base['route']=tuple(base['route'])
    if s.get('package_at'):
        return {'Observed closure':current-then}
    # Hold the preceding issue's load model and scoring window fixed through
    # each swap. Older reports retained only the names of matched workloads.
    if 'occupancy' in old:
        load = old['occupancy']
    else:
        effects = graph.load_effects(s.get('occupancy_samples', []))
        load = _occupancy(s, effects.keys() & previous.get('load_effects', effects))

    def finish():
        jobs = graph.build(base, tuple(base['route'] or ()))
        ends, _ = _schedule(jobs, base['slots'], previous['at'], load)
        return s['now'] + ends['review/package']
    out = {}
    last = finish()
    elapsed=s['now']-previous['at']
    out['Elapsed time']=elapsed
    out['Workload progress' if not s.get('receipt_breaks') else 'Progress and changed receipt evidence']=last-then-elapsed
    fixed={k:dict(v,elapsed=current_checks[k]['elapsed']) for k,v in initial.items()}
    if fixed!=initial:
        base['barriers']=fixed
        t=finish()
        out['Attempt continuity correction']=t-last
        last=t
    if base['barriers']!=current_checks:
        base['barriers']=current_checks
        t=finish()
        if abs(t-last)>.001:
            out['Revised sealing and verification durations']=t-last
        last=t
    for label,keys in [('Routing',('route',)),('Screening and rosters',('blocks','screen','validation','gap')),
                       ('Training rates',('rates',)),('Evaluation timings',('times',)),('Worker availability',('slots',))]:
        if any(base[k] != s[k] for k in keys):
            for k in keys:
                base[k] = s[k]
            t = finish()
            out[label] = t-last
            last = t
    if abs(last-current)>0.001:
        out['Occupancy and dependency reconciliation'] = current-last
    return out


def timing_revision(history):
    """Audit the historical change of model without rewriting its issues.

    Only reconstruct a serial Critic III tail when the archived schedule
    reproduces both study ETAs and the post-study path is unchanged.
    """
    for a,b in zip(history,history[1:]):
        if (a.get('model_version'),b.get('model_version'))!=('eta-v3.1','eta-v3.1.1'):
            continue
        checks=b.get('barriers',{})
        if set(checks)!={'complete/III'} or checks['complete/III']['elapsed']:
            continue
        terms=[]
        for r,cost in ((a,240.),(b,checks['complete/III']['seconds'])):
            controls=r.get('controls') or {}
            n=controls.get('blocks',{}).get('III')
            unit=controls.get('times',{}).get('confirm')
            slots=controls.get('slots')
            eta={v['name']:v.get('eta') for v in r.get('stages',())}
            finish=eta.get(graph.NAMES['III'])
            if not all((n,unit,slots,finish,eta.get(PACKAGE))):
                return
            waves=ceil(n/slots)
            if abs(finish-r['at']-waves*unit-cost)>.01:
                return
            terms.append((waves,unit,eta[PACKAGE]-finish))
        (prior,rate,tail),(current,updated,new_tail)=terms
        if abs(new_tail-tail)>.01 or a['controls']['slots']!=b['controls']['slots']:
            return
        changes={'Elapsed time':b['at']-a['at'],
                 'Completed confirmation work':(current-prior)*rate,
                 'Revised verification duration':checks['complete/III']['seconds']-240.,
                 'Confirmation timing update':current*(updated-rate)}
        return dict(before=a['at'],after=b['at'],changes=changes,net=sum(changes.values()))


def observed_milestones(s, history, warnings):
    done = s['done']
    snap = s['snap']
    actual=signals.accepted(s,history,warnings,LABELS)
    s['package_at'] = actual.get('review/package')
    for key in ('upstream','reset','training','native'):
        if key=='native':
            complete = all(k in done for k in ('events/v1/independent','events/v2/independent',
                                               'verified/earlier','verified/legacy-finals'))
        elif key=='training':
            complete = snap['decisions']==snap['total']
        else:
            complete = snap['done'][key][0]==snap['done'][key][1]
        if complete:
            actual[key] = next((j['eta'] for old in history for j in old['stages']
                                if j['name']==LABELS[key] and j['state']=='complete'),snap['at'])
    return actual


def release(s, rows, result, warnings):
    """Project a local status tick shared by publication and panel drainage.

    The timer runs three minutes after service exit, with 20s accuracy.
    Use recent observed start spacings to include normal execution time.
    A receipt alone never acknowledges the package or grants permission.
    """
    now=s['now']
    recent=rows[-12:]
    gaps=[b['at']-a['at'] for a,b in zip(recent,recent[1:]) if 180<=b['at']-a['at']<=300]
    cycle=median(gaps) if gaps else 180.
    s['poll_interval']=cycle
    grace=cycle+20
    receipt=s.get('package_at') or s.get('package_receipt')
    def status(state, note, times):
        if state in ('delayed','blocked'):
            warnings.append('Local release authorization · '+note)
        return dict(state=state,note=note,cycle=cycle,grace=grace,eta=times[0],
                    low=times[1],high=times[2])
    problem=signals.delivery(s)
    if (s.get('disputed') or s.get('local_mismatch') or
            not s['intent'] or problem or s.get('posted_issue')):
        return status('blocked',problem or 'Missing or conflicting package, intent or proof',[None]*3)
    if s.get('authority_mismatch') and not s.get('local_authority'):
        return status('blocked','Mismatched release identity',[None]*3)
    if (s['authority'] or s.get('local_authority')) and s.get('package_at'):
        return status('observed','Local authorization present · remote posting tracked separately',result)
    if receipt:
        if now-receipt>grace:
            return status('delayed','No local clearance after a normal status cycle',[None]*3)
        # A status read that races the receipt may miss it until the next tick.
        due=max(now,min(receipt+grace,rows[-1]['at']+cycle))
        return status('pending','Awaiting the normal status cycle',[due,now,receipt+grace])
    if not result[0]:
        return status('waiting','Awaiting verified package',[None]*3)
    return status('conditional','Next status cycle after package verification',
                  [result[0]+cycle/2,result[1],result[2]+grace if result[2] is not None else None])


def post(s, result, warnings):
    failed = s['failure']
    if s['posted']:
        return [s['posted']]*3, 'complete'
    attempts=failed.get('attempts',0)
    if (s.get('authority_mismatch') or not s['intent'] or type(attempts)!=int or
            not 0<=attempts<3 or not result[0] or (failed and not 0<failed.get('at',0)<=s['now'])):
        warnings.append('Publication pending authority, verification or manual recovery.')
        return [None]*3, 'blocked'
    # Status polls run three minutes after the previous invocation exits.
    # CLOSE+600 is inclusive for *starts*, not a deadline on in-flight work.
    cycle=s.get('poll_interval',180.)
    origin=s.get('snap',{}).get('at',s['now'])
    retry=failed.get('at',0)+1800
    if failed:
        warnings.append('Publication retry pending. Existing attempt limit still applies.')
    def start(t):
        if t is None:
            return None
        if failed:
            target=max(t,s['now'],retry)
            return origin+max(1,ceil((target-origin)/cycle))*cycle
        return max(t,s['now'])
    starts=[start(t) for t in result]
    s['post_starts']=starts
    dates=[a+gap if a is not None else None for a,gap in zip(starts,(210,45,480))]
    if starts[0]>CLOSE+600:
        warnings.append('No normal automatic posting start remains. An earlier in-flight attempt may still finish.')
        return dates,'hypothetical'
    return dates, 'conditional'


def feasibility(stages, bands, now, stop, concurrent=False):
    """Propagate binding windows, not preparation targets, through the two paths.

    Keep durations as unconstrained what-ifs. An acknowledged prerequisite
    closes that gate, even if an earlier projection was pessimistic.
    """
    by_name = {row['name']: row for row in stages}
    constraints = {}

    def check(name, limit, depends=(), train=None):
        row = by_name[name]
        if row['state']=='complete' or row['eta'] is None:
            row['feasibility'] = row['state']
            constraints[name] = [] if row['state']=='complete' else [(name,limit,None,None)]
            return
        rules = [rule for parent in depends for rule in constraints[parent]]
        if train in bands:
            eta, _, high = bands[train]
            # An empty training barrier releases at t=0.
            if high is None or high > now:
                rules.append((name+' training', TRAIN, eta if eta and eta>now else None, high))
        if 'post_starts' in row:
            central,_,late=row['post_starts']
            # Normal starts are allowed exactly on the boundary.
            rules.append(('Last automatic status start', CLOSE+600, central, late))
        rules.append((name, limit, row['eta'], row['high']))
        constraints[name] = rules
        row['feasibility'] = 'feasible'
        for index, status in ((2, 'infeasible'), (3, 'at risk')):
            hit = next((r for r in rules if r[index] is not None and (r[index]>r[1] if r[0]=='Last automatic status start' else r[index]>=r[1])), None)
            if hit:
                row['feasibility'] = status
                row['constraint'] = dict(stage=hit[0], cutoff=hit[1])
                if status=='infeasible':
                    row['state'] = 'hypothetical'
                    row['note'] += ' · Missed window for ' + hit[0]
                else:
                    row['note'] += ' · Late bound misses window for ' + hit[0]
                break
        if any(rule[3] is None for rule in rules):
            row['high']=None
            if row['feasibility']=='feasible':
                row['feasibility']='unknown'
                row['note']+=' · Unresolved late scenario'
        if any(by_name[parent].get('low') is None and by_name[parent]['state']!='complete'
               for parent in depends):
            row['low']=None

    for k in ('training','upstream','reset'):
        check(LABELS[k], TRAIN)
    check(LABELS['native'], CLOSE, [LABELS['upstream'], LABELS['reset']])
    prior = []
    for study, name in graph.NAMES.items():
        check(name, CLOSE, prior, 'train/'+study)
        prior = [name]
    check(PACKAGE, CLOSE, [TRAINING, *prior, LABELS['native']])
    # Publication and the supplementary path are siblings. A private scoring
    # miss never blocks publication or changes the campaign's actual cutoff.
    check(PUBLISH, TALK, [PACKAGE])
    check('Panel scoring', stop, [] if concurrent else [PACKAGE])
    if 'Panel drainage' in by_name:
        check('Panel drainage', stop, [PACKAGE,'Panel scoring'])
        check(PANEL, FREEZE, ['Panel drainage'])
        check('Arena restoration',stop,['Panel drainage'])
        check('Diagnostic scoring',stop,[PANEL,'Arena restoration'])
    else:
        check(PANEL, FREEZE, ['Panel scoring'])
        check('Diagnostic scoring', stop, [PANEL])
    check(DIAG, stop, ['Diagnostic scoring'])


def report(s, rows, history, scores):
    warnings = []
    actual = observed_milestones(s,history,warnings)
    snap,g,now = s['snap'],s['grant'],s['now']
    s['slots'] = allow(s,warnings)
    warnings.extend(s.get('timing_warnings',[]))
    if s.get('package_cost') is not None and not s['package_cost'].get('projected'):
        # An upgrade after verification can still report the archived estimate.
        proxy=next((r['barriers']['review/package']['seconds'] for r in reversed(history)
                    if r.get('barriers',{}).get('review/package') and
                    r.get('issued_at',r['at'])<s.get('package_receipt',0)),None)
        s['package_cost']['projected']=proxy
    if s.get('unpriced'):
        warnings.append('Timing evidence insufficient · '+', '.join(s['unpriced']))
    base = snap['expected']['all']
    budget = {}
    s['service_samples'] = []
    for x,y in zip(rows,rows[5:]):
        n = y['measurements']-x['measurements']
        if n>=12:
            dt = y['worker_seconds'].get('measure',0)-x['worker_seconds'].get('measure',0)
            s['service_samples'].append(max(.75,min(1.35,dt/n/s['times']['measure'])))
    if s['slots'] and not (s['package_at'] or s.get('package_receipt')):
        bands,scenarios,budget,soon = estimate(s)
        controls = {k:s[k] for k in CONTROLS}
        controls['occupancy'] = s['occupancy']
    else:
        bands,scenarios,soon,controls = {},{},None,None
    if s.get('unpriced') or s.get('disputed'):
        scenarios,budget={},{}
    if s['route'] is None:
        warnings.append('Critic I routing pending. Central times assume no extension. Ranges include all four depth choices.')
    if s.get('package_at') and not s['after']['retired'] and not s['after']['drain']:
        warnings.append('Handover conditional on verified closure and retirement · '+s['after']['deferred'])
    if len(s['blocks']) < 4:
        warnings.append('Unsealed rosters and unmeasured costs are provisional. Bounds are sensitivity scenarios.')
    stages = []
    for key,name in LABELS.items():
        eta,lo,hi = bands.get(key,[None]*3)
        state = 'projected' if eta else 'blocked'
        if key in actual:
            eta = lo = hi = actual[key]
            state = 'complete'
        notes = {'upstream':'Includes mandatory HPO-derived replications', 'reset':'14 individual reset histories',
                 'training':'Last motor update · checkpoint timing', 'native':'Native, legacy and fixed-distance blocks',
                 'review/package':f"{len(s['gates'].get('passed',[]))}/10 checks · {snap['measurements']}/510 points · verified package required"}
        if key.startswith('complete/'):
            st = key.split('/')[1]
            note = (f"{s['blocks'][st]} confirmation blocks left" if st in s['blocks']
                    else f"Provisional · {graph.ROSTERS[st]} participants × 3 blocks")
            if st=='Final' and 'nominate' not in s['done']:
                note += f" · {s['screen']} screens left"
        else:
            note = notes[key]
        if key in s['disputed']:
            state,eta,lo,hi='disputed',None,None,None
            note+=' · Receipt or status conflicts with prior acceptance'
        elif key in s['pending']:
            state,eta,lo,hi='pending',None,None,None
            note+=' · receipt seen, awaiting status acknowledgment'
        elif key not in actual and (key=='review/package' or key.startswith('complete/')):
            chain=tuple(graph.STUDIES)
            deps=([key,'seal/'+key.split('/')[1]] if key!='review/package' else s.get('unpriced',[]))
            if (any(k in deps for k in s.get('unpriced',[])) or
                any(k.startswith(('complete/','seal/')) and (key=='review/package' or
                    chain.index(k.split('/')[1])<=chain.index(key.split('/')[1]))
                    for k in (*s['disputed'],*s.get('unpriced',[])))):
                state,eta,lo,hi='blocked',None,None,None
                note+=' · Dependency evidence unresolved'
        stages.append(dict(name=name,eta=eta,low=lo,high=hi,state=state,note=note,
                           historical_at=s['disputed'].get(key)))
    result = [stages[0][k] for k in ('eta','low','high')]
    permission=release(s,rows,result,warnings)
    cleared=[permission[k] for k in ('eta','low','high')]
    pub,state = post(s,cleared,warnings)
    stages.append(dict(name=PUBLISH,eta=pub[0],low=pub[1],high=pub[2],state=state,
                       note='Release authorization and remote acknowledgement',
                       **({'post_starts':s['post_starts']} if state in ('conditional','hypothetical') else {})))
    p=s['after']
    issue=signals.delivery(s,panel=True) or p.get('panel_gate_issue')
    if issue:
        p['panel_gate_issue']=issue
        warnings.append('Supplementary evidence · '+issue)
    if p.get('concurrent') and s.get('package_at') and not s.get('authority') and not s.get('local_authority') and p.get('drain'):
        p['panel_gate_issue']='Missing release after handoff'
    p['authorization_wait']=signals.allow_wait(s,permission)
    if p['authorization_wait']:
        warnings.append('Panel drainage awaits the normal local release check.')
    after,stop = evidence(s,cleared if s['slots'] else [None]*3,warnings)
    stages.extend(after)
    feasibility(stages, bands, now, stop,s['after'].get('concurrent',False))
    for stage in stages:
        stage['time_basis']=('observed by' if stage['name'] in
            ('Panel scoring','Diagnostic scoring',PANEL,DIAG,TRAINING,'Earlier comparisons',
             'Training prerequisites','Access training') else 'recorded')
        if stage["state"] == "complete":
            stage["actual"] = stage["eta"]
    targets = [('Preparation',CHECKS[0],PACKAGE),('Contingency',CHECKS[1],PACKAGE),
               ('Scoring closes',stop,'Panel scoring'),('Diagnostic window',stop,DIAG),
               ('Evidence freeze',FREEZE,PANEL),('Evidence freeze',FREEZE,DIAG),
               ('Official evidence',FREEZE,PACKAGE),('Training stops',TRAIN,TRAINING),
               ('Scoring stops',CLOSE,PACKAGE),('Presentation',TALK,PUBLISH)]
    vetoes = dict.fromkeys(j['constraint']['stage'] for j in stages if j['feasibility']=='infeasible')
    if vetoes:
        warnings.append('Hypothetical times only for work depending on a missed window · '+', '.join(vetoes))
    prev = history[-1] if history else None
    delta = attribute(s,prev,result[0]) if controls or s['package_at'] else {}
    if prev and prev['stages'][0]['eta'] and result[0]:
        drift = result[0]-prev['stages'][0]['eta']
        if abs(drift)>=900 or any(min(prev['stages'][0]['eta'],result[0])<=t<max(prev['stages'][0]['eta'],result[0])
                                  for _,t,k in targets if k==PACKAGE):
            warnings.append(f'Material change · mandatory finish shifted {drift/60:+.1f} min. See breakdown.')
    if prev:
        earlier = {e['name']:e['eta'] for e in prev['stages']}
        for stage in stages:
            name, t = stage['name'],stage['eta']
            if not (t and earlier.get(name)) or name==PACKAGE:
                continue
            shift = t-earlier[name]
            if abs(shift) >= 900 or any(min(earlier[name],t)<=u<max(earlier[name],t)
                                         for _,u,k in targets if k==name):
                if name in (PANEL,DIAG,PUBLISH):
                    base_delta = sum(delta.values())
                    warnings.append(f'{name} moved {shift/60:+.0f} min · {base_delta/60:+.0f} from mandatory timing'
                                    f' and {(shift-base_delta)/60:+.0f} from its own waits and remaining work.')
    observed = accuracy.predict(rows,'previous')
    short = accuracy.predict(rows,scores['chosen'])
    pred = short
    if soon is not None:
        # Do not predict training through a scoring barrier or a newly empty queue.
        pred = soon if pred is None or soon==0 or pred==0 else max(.8*soon,min(pred,1.2*soon))
    else:
        pred = 0 if s['package_at'] else None
    remaining=max(0,snap['total']-snap['decisions'])
    def capped(speed,seconds=1800):
        if not remaining:
            return 0.
        return None if speed is None else min(max(0.,speed),remaining/seconds)
    return dict(at=now, asof=snap['at'],decision_model=VERSION,model_version=VERSION,warnings=warnings,
                capacity=s.get('capacity',{}),load_effects=s.get('load_effects',[]),
                projected=s.get('projected',{}),training_15m=capped(0 if s['package_at'] else s.get('train_15'),900),
                active_wave=s.get('active_wave'),package_cost=s.get('package_cost'),
                input_times=dict(status=snap['at'],guard=s['gates']['at'],grant=g['at'],
                    panel=p['panel'].get('at'),endpoint=p['endpoint'].get('at'),dashboard=p.get('refresh'),
                    verified=p.get('verified_at'),published=p.get('status_mtime')),
                barriers=s.get('barriers',{}),timing_revision=timing_revision(history),
                release=permission,
                throughput=s['throughput'],routing=s['route'],
                provisional=[k for k in graph.STUDIES if k not in s['blocks']],
                residual_slots=g.get('supplementary',0),
                grant={k:g.get(k,0) for k in ('critic_requested','visual','generic','corrected','supplementary')},
                decisions=snap['decisions'],total=snap['total'],legacy=base,rate=observed,prediction=capped(pred),
                short_30m=capped(short),short_method=scores['chosen'],legacy_30m=accuracy.predict(rows,'legacy'),
                rate_sources=s.get('rate_sources',{}),graph_30m=capped(soon),controls=controls,stages=stages,scenarios=scenarios,attribution=delta,
                costs={k:v/3600 for k,v in budget.items() if v>0},
                deadlines=[dict(label=l,at=t,stage=k) for l,t,k in targets],
                telemetry=dict(panel=s['after']['count'],private_scored_at=s['after'].get('scored_at'),
                               diagnostic_batches=p['endpoint'].get('done'),
                               scope=p.get('scope'), registration=p['endpoint'].get('registration'),
                               dashboard_scope=p.get('dashboard_scope'),frozen=p.get('frozen_page'),
                               grant_at=g['at'],dashboard=s['after']['refresh'],gates=s['gates']['at']))
