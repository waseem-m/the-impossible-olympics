"""Read-only post-drain projection. Predicted handoffs never satisfy a live gate."""
from bisect import bisect_right
from heapq import heapify, heapreplace

from .follow import CHECKS, CLOSE, FREEZE, PANEL, DIAG, cut

SCORE = 'Diagnostic scoring'
ARENA = 'Arena restoration'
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
    return bool(p['drain'] and p['drain'] <= start and end and start <= end
                and end <= (p.get('published_at') or end) and p['cohorts'] == 12 and p['count'] == 36288)


def reviewed(p):
    """Only a durable review after this drain can discharge the one-time page gate."""
    return bool(p.get('review_verified') and p['drain'] and
                p.get('review_at',p['drain'])>=p['drain'])


def normal_restore(p):
    limit = min(cut(30,17,30), FREEZE-2*p['reserve'])
    return bool(p['drain'] and p['restore'] and p['reason']=='Scoring drained'
                and p['drain'] <= p['restore'] < limit and p.get('restore_valid',True))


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


def _advance(t, seconds, busy, *, restart=False):
    """Review and report verification need a clean run. Race prefixes survive a hold."""
    left = seconds
    for begin,end in busy:
        if end <= t:
            continue
        if t+left <= begin:
            break
        if not restart:
            left -= max(0,begin-t)
        t = end
    return t+left


def _remaining(done):
    # Batch zero is the trial in group zero. Its receipt is not a fifth group.
    return [int(done==0)] + [min(132,max(0,132*i-max(1,done))) for i in range(1,5)]


def project(p, now, drain, capacity, factor):
    """Follow the dispatcher barriers. Times past cutoffs are hypothetical."""
    ep = p['endpoint']
    reports = p['reports']
    answer = {PANEL:None, ARENA:None, SCORE:None, DIAG:None}
    if not drain:
        return answer
    if verified(p):
        answer[PANEL] = p.get('checked_at') or p.get('published_at') or p.get('verified_at') or p['refresh']
    elif reviewed(p) and p.get('prior_page_at'):
        answer[PANEL]=p['prior_page_at']
    if normal_restore(p):
        answer[ARENA] = p['restore']
    if p['veto']:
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
    if p.get('invalid') or p['withdrawn'] or not answer[ARENA]:
        return answer
    done = ep.get('done')
    if done is None:
        done = p.get('last_known_batches') or 0
    if done == 528 and p.get('diagnostic_scored_at'):
        answer[SCORE] = p['diagnostic_scored_at']
    if ep.get('stage')=='complete' and ep.get('done')==528 and all(reports):
        answer[SCORE] = answer[SCORE] or reports[-1]
        answer[DIAG] = reports[-1]
        answer['projected'] = {str(m):8448 for m in (15,30,60)}
        return answer
    reason = str(ep.get('reason','')).lower()
    slots = min(8,capacity-8)
    if (slots <= 0 or p.get('arena_busy') or 'arena requests have priority' in reason
            or 'no enrolled diagnostic' in reason):
        return answer

    cuts = [(c-p['reserve'],c+60) for c in (*CHECKS, FREEZE, CLOSE)]
    busy = sorted(windows+cuts)
    t = max(now,answer[PANEL] or now,answer[ARENA])
    if 'dashboard refreshing' in reason and not any(a<=now<b for a,b in windows):
        t = max(t,now+(p.get('dashboard_seconds') or 120)*factor)
    work = []
    def serve(start, seconds, restart=False):
        end = _advance(start, seconds, busy, restart=restart)
        # Estimate actual occupied seconds, excluding overlapping holds.
        if restart:
            work.append((end-seconds,end))
        else:
            left=start
            for a,b in busy:
                if a>=end:
                    break
                if b>left:
                    if a>left:
                        work.append((left,a))
                    left=b
            if left<end:
                work.append((left,end))
        return end
    stage = ep.get('stage','waiting')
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
        if report:
            t = max(t,report)
            continue
        if n:
            # Two new leases per three-second tick. Only active score workers
            # in the current group can carry their grants into this projection.
            active = (ep.get('active') or 0) if stage==f'score-{index}' else 0
            free = [t+3*(max(0,i-active)//2) for i in range(min(slots,n))]
            heapify(free)
            for _ in range(n):
                end = serve(free[0],unit)
                heapreplace(free,end)
                arrivals.append(end)
            t = max(free)
        if index==3 and not answer[SCORE]:
            answer[SCORE] = t
        t = serve(t,75*factor,True)
    if t < limit:
        answer['diagnostic_workers'] = {
            str(m):sum(max(0,min(now+60*m,b)-a) for a,b in work)/(60*m)
            for m in (15,30,60)}
        answer[DIAG] = t
        answer[SCORE] = answer[SCORE] or reports[-1]
        answer['projected'] = {str(m):16*(done+sum(t<=now+60*m for t in arrivals))
                               for m in (15,30,60)}
    return answer
