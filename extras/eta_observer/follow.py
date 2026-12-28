"""Project the post-package pipeline without authorizing any action."""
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


def timeline(p, now, origin, capacity, factor):
    """Unconstrained times for risk reporting. Holds supersede these projections."""
    cap = min(21,capacity)
    panel, ep = p['panel'], p['endpoint']
    clocks = {}
    # Midpoints are provisional until transfer, verification and real batches arrive.
    start = max(now,origin)
    score = start
    if not (p.get('retired') or panel.get('retired')):
        score += 300*factor
    if not p['qualified']:
        score += 1200*factor
    done = (p['count'] or 0)//16
    if not p['trial'] and not done:
        score += 45*factor
        done = 1
    unit = 4.02*3600/2268 + 1.5
    if p.get('panel_unit'):
        unit = p['panel_unit']
    for arrivals in COHORTS:
        total = arrivals*28
        score += batch_time(max(0,total-done),unit*factor,cap)
        done = max(0,done-total)
    clocks['Panel scoring'] = p['drain'] or score
    verified = p['drain'] and p['cohorts']==12 and p['refresh'] >= p['drain']
    clocks[PANEL] = p['refresh'] if verified else max(now,clocks['Panel scoring'])+420*factor
    t = max(now,clocks[PANEL],p['restore'] or (clocks['Panel scoring']+60))
    start_done = ep.get('done')
    if start_done is None:
        start_done = p.get('last_known_batches') or 0
    if not start_done and not ep.get('stage','').startswith(('score','report','complete')):
        t = window(t,(45 if ep.get('stage')=='trial' else 480)*factor,p['reserve'])
    dcap = min(8,max(1,cap-8))  # Reserve eight Arena slots as well as capping scorers.
    unit = p.get('diagnostic_unit',1.338*3600/528 + 1.5)
    for group, completed in enumerate(p['reports'],1):
        if completed:
            t = max(t, completed)
            continue
        left = max(0,min(132,132*group-max(start_done,1)))
        t = window(t,batch_time(left,unit*factor,dcap),p['reserve'])
        if group==4:
            clocks['Diagnostic scoring'] = t
        t = window(t,75*factor,p['reserve'])
    clocks.setdefault('Diagnostic scoring',p['reports'][-1] or t)
    clocks[DIAG] = (p['reports'][-1] or t) if ep.get('stage')=='complete' else t
    return clocks


def evidence(s, forecasts, warnings):
    p, g, now = s['after'], s['grant'], s['now']
    stop = min(cut(30,17,30), FREEZE-2*p['reserve'])
    available = 21-g['visual']-g['critic_requested']
    stage = p['panel'].get('stage','handover')
    endpoint = p['endpoint']
    ep_stage = endpoint.get('stage','waiting')
    verified = p['drain'] and p['cohorts']==12 and p['refresh'] >= p['drain']
    demo_done = not p.get('invalid') and ep_stage == 'complete' and all(p['reports']) and endpoint.get('done')==528
    # The dashboard refresh timestamp advances after success. Use the first observed one.
    if verified:
        p['refresh'] = p.get('checked_at',p['refresh'])
    has_panel = p['count'] is not None
    panel_hold = p['veto'] or available<=0 or p['count'] is None and not p['drain']
    ep_hold = p.get('invalid') or p['withdrawn'] or p['veto'] or bool(p['restore'] and
                (p['reason']!='Scoring drained' or not p['drain'] or p['restore']<p['drain']))
    if s.get('package_at') and not demo_done:
        if any(g.get(k,0) for k in ('visual','critic_requested','target','count','corrected')):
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
    if endpoint and now-endpoint.get('at',0) > 180 and not demo_done:
        ep_hold = True
        warnings.append('Stale diagnostic signal.')
    if s.get('package_at') and (g.get('generic') or g.get('generic_budget')) and p.get('retired'):
        panel_hold = True
        warnings.append('Retirement or ownership reconciliation pending.')
    if not verified and now-p['refresh']>1200:
        panel_hold = True
        warnings.append('No fresh dashboard progress.')
    why = str(endpoint.get('reason','')).lower()
    if p['drain'] and not demo_done and (g['visual'] or ('arena' in why and 'restoration' not in why)):
        ep_hold = True
        warnings.append('Arena has priority. Diagnostic resumption time unknown.')
    if available<=8:
        ep_hold = True
    outcomes = [timeline(p,now,t,available,f) if t and available>0 else {}
                for t,f in zip(forecasts,(1.,.75,1.65))]
    rows = []
    batches = endpoint.get('done',0)
    count_note = 'Progress pending' if batches is None else f'{batches*16:,} / 8,448'
    if batches is None and p.get('last_known_batches') is not None:
        count_note += f" · last observed {16*p['last_known_batches']:,}"
    details = [
        ('Panel scoring',p['drain'],panel_hold,
         f"{p['count']:,} / 36,288 committed · {stage}" if has_panel else 'Progress unavailable'),
        (PANEL, p['refresh'] if verified else None, panel_hold,
         f"{p['cohorts']} / 12 cohorts verified · after drain and dashboard refresh"),
        ('Diagnostic scoring',p['reports'][-1] if demo_done else None,ep_hold or panel_hold,
         f"{count_note} · {ep_stage} · up to eight slots"),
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
        elif eta >= (FREEZE if name==PANEL else stop):
            state='outside window'
        else:
            state='conditional'
        rows.append(dict(name=name,state=state,eta=eta,low=lo,high=hi,note=note))
    return rows,stop
