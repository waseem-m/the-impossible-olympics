"""Project supplemental work alongside the protected schedule without authorizing any action."""
from datetime import datetime
from math import ceil
from zoneinfo import ZoneInfo

TZ = ZoneInfo('Asia/Jerusalem')


def cut(day, hour, minute=0):
    return datetime(2026, 12, day, hour, minute, tzinfo=TZ).timestamp()


CHECKS = (cut(29,18),cut(30,6))
FREEZE = cut(30,18)
TRAIN = cut(31,6,30)
CLOSE = cut(31,8,30)
TALK = cut(31,9,45)
# Deployments unique to each successive cohort, after shared references.
COHORTS = (3,3,4,10,24,3,9,6,9,6,2,2)
PANEL = 'Supplementary panel'
DIAG = 'Endpoint diagnostic'
PACKAGE = 'Mandatory package'
PUBLISH = 'Publication'


def window(t, seconds, reserve):
    """An endpoint task spanning a freeze yields until after the refresh."""
    for c in CHECKS:
        if t < c+60 and t+seconds >= c-reserve:
            t = c+60-max(0,(c-reserve)-t)
    return t+seconds


def batch_time(count, seconds, slots):
    # A cohort starts with up to two leases and can ramp by two every three seconds.
    if not count:
        return 0
    if slots < 1:
        raise ValueError('No capacity')
    return ceil(count/slots)*seconds + 3*((min(count,slots)-1)//2)


def timeline(p, now, origin, capacity, factor, profile=()):
    """Compute on surplus. Only a verified package can release a drained panel."""
    from . import diagnostic, parallel
    clocks={}
    if p.get('scored_at'):
        score=p['scored_at']
        clocks['panel']={m:36288 for m in ('15','30','60')}
        clocks['workers']={m:0. for m in clocks['panel']}
    elif p.get('concurrent'):
        path=parallel.project(p,now,profile,capacity,factor)
        score=path.get('score')
        clocks['panel']=path.get('panel',{})
        clocks['workers']=path.get('workers',{})
    else:
        # Original sequential transfer route for pre-retirement observations.
        score=max(now,origin)
        if not (p.get('retired') or p['panel'].get('retired')):
            score+=300*factor
        if not p['qualified']:
            score+=1200*factor
        done=(p['count'] or 0)//16
        if not p['trial'] and not done:
            score+=45*factor
            done=1
        for i,arrivals in enumerate(COHORTS):
            total=arrivals*28
            score+=batch_time(max(0,total-done),parallel.service(p,i,factor),capacity)
            done=max(0,done-total)
    clocks['Panel scoring']=p.get('scored_at') or p['drain'] or score
    drain=p['drain'] or (max(now,origin,score)+6 if score else None)
    clocks['Panel drainage']=drain
    clocks.update(diagnostic.project(p,now,drain,capacity,factor))
    return clocks


def evidence(s, forecasts, warnings):
    p, g, now = s['after'], s['grant'], s['now']
    stop = min(cut(30,17,30), FREEZE-2*p['reserve'])
    available = 21-g['visual']-g['critic_requested']
    stage = p['panel'].get('stage','handover')
    endpoint = p['endpoint']
    ep_stage = endpoint.get('stage','waiting')
    from . import diagnostic
    verified=diagnostic.verified(p)
    demo_done = not p.get('invalid') and ep_stage == 'complete' and all(p['reports']) and endpoint.get('done')==528
    has_panel = p['count'] is not None
    panel_hold = p['veto'] or available<=0 or p['count'] is None and not p['drain']
    ep_hold = p.get('invalid') or p['withdrawn'] or p['veto'] or bool(p['restore'] and
                (p['reason']!='Scoring drained' or not p['drain'] or p['restore']<p['drain']))
    if p.get('sample_issue'):
        warnings.append('Allocation sample unavailable · '+p['sample_issue'])
    if p.get('concurrent') and (g.get('generic') or g.get('generic_budget') or
             p.get('sample_issue') or (not p['drain'] and
             (g['visual'] or g['critic_requested'] or g.get('count') or not p['qualified']
              or not p['trial']))):
        panel_hold=True
    if p.get('concurrent') and not s.get('package_at'):
        latest=s.get('snap',{}).get('slower',{}).get('all',0)
        if latest>cut(30,6):
            panel_hold=True
            warnings.append('Dispatcher reserve for mandatory work is binding.')
    if (p.get('concurrent') or s.get('package_at')) and not demo_done:
        if s.get('package_at') and any(g.get(k,0) for k in ('visual','critic_requested','target','count','corrected')):
            if p['drain']:
                ep_hold = True
            else:
                panel_hold = True
        usage = g.get('usage',{})
        if usage:
            gib = 1<<30
            burst = max(21*(gib//8), usage.get('projected',0))
            if (usage['shared'] <= 25*gib+burst+3*gib//2+2*gib+(250<<20)
                    or usage['local'] <= 23*gib+21*(gib//8)+(250<<20)):
                panel_hold = True
                warnings.append('Insufficient reported headroom for supplementary leases.')
    if panel_hold or ep_hold:
        warnings.append('Optional work has a veto, unavailable capacity or missing evidence. No automatic release assumed.')
    if now >= stop and not demo_done:
        warnings.append('Private scoring window closed. Times after the stop show hypothetical workload only.')
    if not p['panel'] and p.get('monitor') and p['monitor']!='mandatory work pending':
        warnings.append('Transfer monitor · '+str(p['monitor'])[:140])
    if p['panel'].get('reason') and not p['drain']:
        warnings.append('Panel status · '+str(p['panel']['reason'])[:180])
    if endpoint.get('reason') and not demo_done:
        warnings.append('Diagnostic status · '+str(endpoint['reason'])[:180])
    if p['panel'] and not p['drain'] and now-p['panel'].get('at',0)>180:
        panel_hold = True
        warnings.append('Stale supplementary dispatcher signal.')
    if endpoint and not 0<=now-endpoint.get('at',0)<=180 and not demo_done:
        ep_hold = True
        warnings.append('Stale diagnostic signal.')
    if s.get('package_at') and (g.get('generic') or g.get('generic_budget')) and p.get('retired'):
        panel_hold = True
        warnings.append('Retirement or ownership reconciliation pending.')
    if not verified and not diagnostic.reviewed(p) and now-p['refresh']>1200:
        panel_hold = True
        warnings.append('No fresh dashboard progress.')
    why = str(endpoint.get('reason','')).lower()
    if p['drain'] and not demo_done and (g['visual'] or ('arena' in why and 'restoration' not in why)):
        ep_hold = True
        warnings.append('Arena has priority. Diagnostic resumption time unknown.')
    if any(token in why for token in ('unresolved diagnostic failures','lost diagnostic trial',
             'no enrolled diagnostic','changed report','missing panel review','missing normal arena',
             'closed panel evidence','withdrawal','stale diagnostic','verification required')):
        ep_hold=True
    if available<=8:
        ep_hold = True
    outcomes = [timeline(p,now,t,available,f,profile) if t and available>0 else {}
                for t,f,profile in zip(forecasts,(1.,.75,1.65),s.get('profiles',[()]*3))]
    central=outcomes[0]
    if not panel_hold and central:
        s['projected']={'panel':central.get('panel',{})}
        if not ep_hold:
            s['projected']['diagnostic']=central.get('projected',{})
            a,b=central.get('workers',{}),central.get('diagnostic_workers',{})
            if a or b:
                s['projected']['workers']={m:a.get(m,0)+b.get(m,0) for m in set(a)|set(b)}
    rows = []
    batches = endpoint.get('done')
    count_note = 'Progress pending' if batches is None else f'{batches*16:,} / 8,448'
    if batches is None and p.get('last_known_batches') is not None:
        count_note += f" · last observed {16*p['last_known_batches']:,}"
    done_at=p.get('scored_at') or p['drain']
    checked=(p.get('checked_at') or p.get('published_at') or p.get('verified_at') or p['refresh']) if verified else None
    score_note=(f"{p['count']:,} / 36,288 on dashboard · {stage}" if has_panel else 'Dashboard count unavailable')
    if done_at:
        score_note+=f" · private scoring finished by this time ({p.get('score_source','drain')})"
    if diagnostic.reviewed(p) and p.get('prior_page_at'):
        checked=p['prior_page_at']
    details = [
        ('Panel scoring',done_at,panel_hold,score_note),
        (PANEL, checked, panel_hold,
         '12 / 12 verified on the admitted page' if checked else
         f"{p['cohorts']} / 12 cohorts verified · after drain and dashboard refresh"),
        ('Panel drainage',p['drain'],panel_hold,'Requires sealed package and zero physical occupancy'),
        ('Arena restoration',p['restore'] if diagnostic.normal_restore(p) else None,panel_hold,
         'Requires normal scoring drainage'),
        ('Diagnostic scoring',p.get('diagnostic_scored_at') or (p['reports'][-1] if demo_done else None),ep_hold or panel_hold,
         f"{count_note} · {ep_stage} · "+(f"{endpoint['slots']} granted slots" if p['drain'] and 'slots' in endpoint else "up to eight slots")),
        (DIAG,p['reports'][-1] if demo_done else None,ep_hold or panel_hold,
         f"{sum(bool(x) for x in p['reports'])} / 4 cumulative reports · requires normal Arena restoration"),
    ]
    for name,actual,held,note in details:
        eta,lo,hi = (m.get(name) for m in outcomes)
        if actual:
            eta = lo = hi = actual
            state = 'complete'
        elif held or not eta:
            state,eta,lo,hi = 'blocked',None,None,None
        else:
            if not lo or not hi:
                warnings.append('An unresolved wait prevents a complete sensitivity range for '+name)
            lo,hi=min(eta,lo or eta,hi or eta),max(eta,lo or eta,hi or eta)
            state='outside window' if eta >= (FREEZE if name==PANEL else stop) else 'conditional'
        rows.append(dict(name=name,state=state,eta=eta,low=lo,high=hi,note=note))
    return rows,stop
