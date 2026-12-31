"""Read-only post-drain projection. Predicted handoffs never satisfy a live gate."""
from bisect import bisect_right
from heapq import heapreplace

from .follow import CHECKS, CLOSE, FREEZE, PANEL, DIAG, cut, scoring_stop

SCORE = 'Diagnostic scoring'
ARENA = 'Arena restoration'
# dispatch.after_panel publishes exceptions alongside the previous stage and
# count. Only a successful plan can advance the proof. Separate routine waits
# with a forecast from scheduling holds with no estimate for recovery.
RESERVE_HOLD = 'Rollback, withdrawal, protected work or time reserve'
WAITS = (
    'Dashboard refreshing', 'Waiting for Arena restoration', 'Waiting for post-panel checks',
    'Waiting for verified full-panel dashboard', 'Unreconciled physical occupancy',
    'database is locked', 'database table is locked', 'database is busy',
)
HOLDS = (
    'Arena requests have priority', 'Stale scheduling information', 'Scoring held',
    'Mandatory deadline threatened', 'Generic admission not fenced', 'Resource pressure',
    'Combined worker ceiling', 'Storage protection', 'Allocation exceeds capacity',
    'Oversubscribed lease', 'Worker not counted by the upstream coordinator',
    'Release gates unavailable', 'Stale or inconsistent verification status',
    'Independent scoring held by G1–G7', 'Evidence unavailable or invalid',
    'Residual authorization withdrawn', 'Inconsistent physical accounting',
    'Dispatcher change or hold', 'Higher-priority demand', 'Waiting for full dashboard',
    'Dashboard was refreshed during review', 'Foreign diagnostic phase',
)
# With no history, distinguish explicit proof rejections from an operational
# exception. Once a proof exists, even an unfamiliar failure must withhold it.
REJECTIONS = (
    'Changed ', 'Lost ', 'Conflicting ', 'Broken ', 'Damaged ', 'Invalid ', 'Missing ',
    'Incomplete ', 'Unverified ', 'Unsafe ', 'Diagnostic progress lost',
    'Work before first batch verification', 'Trial readback failed', 'Withdrawal or changed delivery',
    'Different release build', 'Unreviewed source change', 'Unresolved diagnostic failures',
)


def _status(ep):
    """Classify the dispatcher's reason independently of its retained counters."""
    stage=ep.get('stage','waiting')
    reason=str(ep.get('reason',''))
    if reason in ('',stage) or (stage=='complete' and reason=='All four groups verified'):
        return 'success'
    if reason in WAITS or reason=='Draining '+str(stage):
        return 'wait'
    if reason==RESERVE_HOLD:
        return 'reserve'
    if reason in HOLDS:
        return 'hold'
    if reason.startswith(REJECTIONS) or reason.endswith((' changed',' revoked',' mismatch')):
        return 'rejected'
    return 'unknown'


# OnCalendar in addition to OnUnitActiveSec=10min. A calendar activation
# starts the next ten-minute cycle. The timer cannot overlap its own service.
EXTRA = tuple(cut(d, h, m) for d, h, minutes in (
    (29, 17, (15,30,45,51,56)), (29, 18, (0,)),
    (30, 5, (30,45,51,56)), (30, 6, (0,)),
    (30, 17, (0,30,45,51,56)), (30, 18, (0,)),
    (31, 8, (0,15,21,26,30))) for m in minutes)


def verified(p):
    """Use the refresh start for admission, never the newer publication time."""
    start = p['refresh']
    end = p.get('verified_at', start)  # Legacy fixtures carry only one timestamp.
    return bool(not p.get('panel_gate_issue') and p['drain'] and p['drain'] <= start and end and start <= end
                and end <= (p.get('published_at') or end) and p['cohorts'] == 12 and p['count'] == 36288)


def reviewed(p):
    """Only a durable review after this drain can discharge the one-time page gate."""
    return bool(p.get('review_verified') and p['drain'] and
                p.get('review_at',p['drain'])>=p['drain'])


def normal_restore(p):
    limit = scoring_stop(p)
    return bool(p['drain'] and p['restore'] and p['reason']=='Scoring drained'
                and p['drain'] <= p['restore'] < limit and p.get('restore_valid',True))


def group(ep):
    """A dispatcher in report-3 has acknowledged only groups 0, 1 and 2."""
    stage,done=ep.get('stage'),ep.get('done')
    if ep.get('total',528)!=528:
        return -1
    if stage is None:
        return 0 if not ep else -1
    if stage=='waiting':
        return 0 if done is None else -1
    if type(done) is not int:
        return -1
    if (stage=='review' and done==0) or (stage=='trial' and done in (0,1)):
        return 0
    if stage=='complete' and done==528:
        return 4
    for i in range(4):
        if stage==f'score-{i}' and max(1,132*i)<=done<=132*(i+1):
            return i
        if stage==f'report-{i}' and done==132*(i+1):
            return i
    return -1


def admission_hold(p, now):
    """Allow known waits. An arbitrary dispatcher error has no recovery ETA."""
    ep=p['endpoint']
    if p.get('invalid') or p.get('panel_gate_issue') or p['withdrawn'] or p['veto'] or p.get('arena_busy'):
        return True
    if (group(ep)<0 or p.get('diagnostic_dispute') or p.get('diagnostic_issue')
            or ('at' in ep and not 0<=now-ep['at']<=180)):
        return True
    if any(type(ep.get(k,0)) is not int or not 0<=ep.get(k,0)<=8 for k in ('active','slots')):
        return True
    status=_status(ep)
    if status=='reserve':
        return now<scoring_stop(p) and not any(c-p['reserve']<=now<c+60 for c in CHECKS)
    return status not in ('success','wait')


def _legacy_score(history, handoff, accepted, now):
    """Recover only the time bound for an already corroborated full receipt.

    Version 3.1.3 saved the registration and acknowledgments in its cache but
    dated scoring in its issued dashboard. Never infer a new completion from
    an unscoped count. At worst the final acknowledgment bounds scoring.
    """
    if history:
        row=history[-1]
        actual={r['name']:r.get('actual') for r in row.get('stages',())
                if r.get('state')=='complete'}
        score=actual.get(SCORE)
        issued=row.get('issued_at',row.get('at',0))
        if (row.get('model_version')=='eta-v3.1.3'
                and row.get('telemetry',{}).get('diagnostic_batches')==528
                and [actual.get('Panel drainage'),actual.get(ARENA)]==handoff
                and actual.get(DIAG)==accepted and score
                and handoff[1]<=score<=accepted<=issued<=now):
            return score
    return accepted


def acknowledged(p, now, cache=None, history=()):
    """Keep the original proof separate from the currently matching prefix.

    An ordinary heartbeat rechecks only the final report. No permitted metadata
    can reconcile a disputed prefix. Keep it until authoritative reconciliation.
    """
    ep=p['endpoint']
    at=ep.get('at',now)
    reports=p['reports']
    identities=p.get('report_ids',reports) if cache is not None else reports
    prefix=group(ep)
    live=cache is not None
    old=(cache or {}).get('diagnostic_ack',{})
    current=[0]*4
    handoff=[p.get('drain'),p.get('restore')]
    registration=ep.get('registration')
    known=old.get('registration')
    reason=str(ep.get('reason',''))
    status=_status(ep)
    prior_proof=old.get('scored_at') or any(old.get('accepted',()))
    dispute=old.get('dispute')
    # In-memory projections can use already validated markers. Live readings
    # also require a known scope, explicit registration and current heartbeat.
    recent=bool(ep.get('at') and 0<=now-at<=180)
    same=not old or (old['scope']==handoff and old.get('identity',p.get('scope'))==p.get('scope')
                     and (not registration or registration==known))
    if not same:
        dispute=dispute or ('Diagnostic registration changed' if registration and registration!=known
                            else 'Diagnostic handoff or Arena restoration changed')
    elif old and not normal_restore(p):
        dispute=dispute or 'Missing normal Arena restoration'
    # A dispatcher can stop immediately after a rejection. A newer explicit
    # veto must still invalidate old proof when its heartbeat has aged out.
    elif ((recent and (status=='rejected' or (prior_proof and status=='unknown'))) or
          (status=='rejected' and prior_proof and old.get('at',0)<at<=now)):
        dispute=dispute or reason
    elif old and recent and at>=old.get('at',0) and ep.get('done') is not None and prefix>=0:
        if ep['done']<(old.get('batches') or 0) or prefix<sum(bool(x) for x in old['accepted']):
            dispute=dispute or 'Diagnostic progress regressed'
    if old and same and not dispute:
        for i,accepted in enumerate(old['accepted']):
            if not accepted:
                break
            if (reports[i]!=old['markers'][i] or not reports[i]
                    or old.get('ids',identities)[i]!=identities[i]):
                dispute=dispute or f'Changed report {i+1}'
                break
            current[i]=accepted
    if (old and not dispute and same and known and registration==known and all(current)
            and not old.get('identity') and old.get('batches')==528
            and current[-1]<=now and not old.get('scored_at')):
        old['scored_at']=_legacy_score(history,handoff,current[-1],now)
    if dispute:
        p['diagnostic_dispute']=dispute
        p.pop('diagnostic_scored_at',None)
    elif old and recent and at<old.get('at',0):
        p['diagnostic_issue']='Diagnostic heartbeat regressed'
    fresh=(not admission_hold(p,now) and normal_restore(p) and (not live or
           (recent and registration and ep.get('done') is not None and p.get('scope',True)
            and status=='success'
            and p['restore']<=at<scoring_stop(p) and not p.get('sample_issue'))))
    if fresh:
        for i in range(sum(bool(x) for x in current),prefix):
            mark=reports[i]
            if (not mark or not identities[i] or mark>at or (i and mark<reports[i-1])
                    or (live and mark<p['restore'])):
                break
            current[i]=at if live else mark
    if not live:
        return current
    # Retain all identities and timestamps on a disagreement. A null counter
    # during restart has no authority to change a prior count or acknowledgment.
    if fresh or (dispute and not old):
        old=cache['diagnostic_ack']=dict(scope=handoff,identity=p.get('scope'),
                registration=registration,markers=list(reports),ids=list(identities),
                accepted=list(current),at=at,batches=ep.get('done') if fresh else None,
                scored_at=old.get('scored_at'))
    if old:
        if dispute:
            old['dispute']=dispute
        if same and ep.get('done') is None and old.get('batches') is not None:
            p['last_known_batches']=old['batches']
        if fresh and ep.get('done')==528:
            observed=old.get('scored_at') or p.get('diagnostic_scored_at') or at
            old['scored_at']=min(observed,current[-1] or at)
        if same and not dispute and old.get('scored_at'):
            p['diagnostic_scored_at']=old['scored_at']
        p['diagnostic_history']=old
    return current


def _cycles(p, now, until, factor):
    """Project busy intervals, including unsuccessful/overlapping refresh cycles."""
    seconds = max(1, p.get('dashboard_seconds') or 120) * factor
    t = p.get('last_refresh_start') or p['refresh'] or now
    # Bound old anchors. Include the last calendar day to restore timer phase.
    if t < now-86400:
        t += ((now-t-86400)//600)*600
    i = bisect_right(EXTRA,t)
    step = max(600,seconds)
    while t < until:
        t = min(t+step, EXTRA[i]) if i < len(EXTRA) else t+step
        i = bisect_right(EXTRA,t+seconds-1e-6,i)
        if t+seconds > now:
            yield t,t+seconds


def _advance(t, seconds, busy, *, restart=False, lane=0, work=None):
    """Review and report verification restart. Race prefixes survive holds.

    After each interruption, the first pair can resume at the next opening.
    Each subsequent pair needs another tick, even with a partial batch.
    """
    delay=3*(lane//2)
    left=seconds
    for begin,end in busy:
        if end+delay<=t:
            continue
        if t+left<=begin:
            break
        if t<begin:
            if work is not None:
                work.append((t,begin))
            if not restart:
                left-=begin-t
        t=end+delay
    if work is not None:
        work.append((t,t+left))
    return t+left


def _remaining(done):
    # Batch zero is the trial in group zero. Its receipt is not a fifth group.
    return [int(done==0)] + [min(132,max(0,132*i-max(1,done))) for i in range(1,5)]


def project(p, now, drain, capacity, factor):
    """Follow the dispatcher barriers. Times past cutoffs are hypothetical."""
    ep = p['endpoint']
    reports = p.get('acknowledged') or acknowledged(p,now)
    answer = {PANEL:None, ARENA:None, SCORE:None, DIAG:None}
    stop=scoring_stop(p)
    if not drain:
        return answer
    if verified(p):
        answer[PANEL] = p.get('checked_at') or p.get('published_at') or p.get('verified_at') or p['refresh']
    elif reviewed(p) and p.get('prior_page_at'):
        answer[PANEL]=p['prior_page_at']
    if normal_restore(p):
        answer[ARENA] = p['restore']
    if p['veto'] or p.get('panel_gate_issue'):
        return answer
    # Both prerequisites can complete in parallel. Require the *next* success
    # when the last page started too soon or failed. Stress one missed cycle.
    limit = max(now,drain)+86400
    windows = list(_cycles(p,now,limit,factor))
    if not answer[PANEL] and not reviewed(p):
        skip = p.get('missed_refreshes',0) + int(factor>1)
        good = [end for start,end in windows if start >= drain]
        if len(good) <= skip:
            return answer
        answer[PANEL] = good[skip]
    if not p['restore']:
        answer[ARENA] = (max(now,drain)//60+1)*60
    if admission_hold(p,now) or not answer[ARENA]:
        return answer
    done = ep.get('done')
    if done is None:
        done = p.get('last_known_batches') or 0
    if done == 528 and p.get('diagnostic_scored_at'):
        answer[SCORE] = p['diagnostic_scored_at']
    if all(reports):
        answer[SCORE] = answer[SCORE] or reports[-1]
        answer[DIAG] = reports[-1]
        answer['projected'] = {str(m):8448 for m in (15,30,60)}
        return answer
    reason = str(ep.get('reason','')).lower()
    slots = min(8,capacity-8)
    if slots <= 0 or group(ep)>sum(bool(v) for v in reports):
        return answer

    cuts = [(c-p['reserve'],c+60) for c in (*CHECKS, FREEZE, CLOSE)]
    t = max(now,answer[PANEL] or now,answer[ARENA])
    if 'dashboard refreshing' in reason and not any(a<=now<b for a,b in windows):
        windows.append((now,now+(p.get('dashboard_seconds') or 120)*factor))
    busy = sorted(windows+cuts)
    work = []
    def serve(start, seconds, restart=False, lane=0):
        return _advance(start,seconds,busy,restart=restart,lane=lane,work=work)
    stage = ep.get('stage','waiting')
    if not stage.startswith('score-') and (ep.get('slots')==0 or ep.get('active')==0):
        t=max(t,now+3)
    # Readback of the entire dashboard and three parity races. Use the actual
    # page duration as a proxy until a successful exit receipt is available.
    if not (reviewed(p) or done or stage.startswith(('score-', 'report-', 'trial'))):
        t = serve(t,((p.get('dashboard_seconds') or 120)+15)*factor,True)
        if t >= limit:  # no uninterrupted review interval
            return answer
    trial,*groups = _remaining(done)
    unit = (p.get('diagnostic_unit') or (1.338*3600/528 + 1.5))*factor
    fit=p.get('diagnostic_fit',{})
    if factor>1:
        unit=max(unit,fit.get('high',unit))
    elif factor<1:
        unit=min(unit,fit.get('low',unit))
    arrivals = []
    if trial:
        t = serve(t,unit)
        arrivals.append(t)
    if not (p.get('trial_verified') or done>1 or stage.startswith(('score-', 'report-'))):
        t = serve(t,35*factor,True)
    for index,(n,report) in enumerate(zip(groups,reports)):
        if report or (ep.get('done') is None and done>132*(index+1) and p['reports'][index]):
            # A previous count can price remaining work, never certify a report.
            t = max(t,report)
            continue
        if n:
            # Two new leases per three-second tick. Only active score workers
            # in the current group can carry their grants into this projection.
            current=stage==f'score-{index}' and t==now
            # Status is written *after* the current tick. Count revoking
            # children as physical occupancy only. No new pair until t+3.
            initial=min(slots,2)
            if current:
                initial=min(slots,ep.get('slots',slots),ep.get('active',initial))
            free=[(t if i<initial else t+3*(1+(i-initial)//2),i)
                  for i in range(min(slots,n))]
            for _ in range(n):
                begin,lane=free[0]
                end = serve(begin,unit,lane=lane)
                heapreplace(free,(end,lane))
                arrivals.append(end)
            t = max(free)[0]
        if index==3 and not answer[SCORE]:
            answer[SCORE] = t
        t = serve(t,75*factor,True)
    # Keep hypothetical timestamps for deadline diagnosis. Only executable
    # service can contribute occupancy or committed counts to a horizon.
    answer['diagnostic_workers'] = {
        str(m):sum(max(0,min(stop,now+60*m,b)-a) for a,b in work)/(60*m)
        for m in (15,30,60)}
    answer['projected'] = {str(m):16*(done+sum(a<stop and a<=now+60*m for a in arrivals))
                           for m in (15,30,60)}
    if t < limit:
        answer[DIAG] = t
    return answer
