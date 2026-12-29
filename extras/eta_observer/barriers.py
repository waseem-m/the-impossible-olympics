"""Infer serial study costs from existing status counters and receipt timestamps.

Counts are estimates. No enrolment, roster, timing log or scientific payload
is opened. Timing inputs come from bounded, aggregate operational records.
"""
from bisect import bisect_left
from statistics import median

from .graph import ROSTERS, STUDIES


def sizes(rows):
    # The first sealed snapshot can already be several confirmations in.
    # Other completions in the same interval make the task delta an upper
    # bound. Each participant has exactly three blocks. Never substitute the
    # dwindling number of outstanding blocks for the full verification load.
    out={}
    prev=None
    for r in rows:
        for st,packet in r.get('workload',{}).items():
            if st in out or not packet.get('sealed') or st not in STUDIES:
                continue
            n=packet['blocks']
            if (prev is not None and 'completed_tasks' in r and 'completed_tasks' in prev
                    and 0<r['at']-prev['at']<=600 and n>0):
                # Include all completions as a conservative upper bound.
                delta=max(0,r['completed_tasks']-prev['completed_tasks'])
                lower=(n+2)//3
                upper=max(lower,(n+delta)//3)
                out[st]=dict(min_actors=lower,max_actors=upper,actors=round((lower+upper)/2),
                             basis='first sealed interval')
            else:
                out[st]=dict(actors=max(ROSTERS[st],(n+2)//3),basis='provisional')
        prev=r
    return out


def infer(s,rows):
    """Price only completed serial predecessors. Do not train on an active tail."""
    rows=[r for r in rows if r['at']<=s['now']]
    if not rows:
        return {}
    stamps=[r['at'] for r in rows]
    volumes=sizes(rows)
    result={}
    for kind,prior in [('seal',90.),('complete',240.)]:
        totals=[r.get('worker_seconds',{}).get(kind,0) for r in rows]
        # Require an observed clean baseline. Do not difference across resets.
        if totals[0]!=0 or any(b<a for a,b in zip(totals,totals[1:])):
            continue
        baseline=0.
        history=[]
        for st in STUDIES:
            key=kind+'/'+st
            size=volumes.get(st,dict(actors=ROSTERS[st],basis='provisional'))
            actor_count=size['actors']
            if key in s['done']:
                # A receipt can arrive between status ticks. Wait for the next
                # counter before using that stage to estimate subsequent work.
                pos=bisect_left(stamps,s['done'][key])
                if pos>=len(rows) or stamps[pos]-s['done'][key]>600:
                    break
                value=totals[pos]-baseline
                if value<=0:
                    break
                history.append(dict(stage=st,seconds=value,**size))
                baseline=totals[pos]
                continue
            elapsed=_active(s,rows,totals[-1]-baseline)
            rates=[v['seconds']/v['actors'] for v in history]
            # Pool small samples, retaining weight for the latest (most
            # comparable) predecessor. The fallback is used only at cold start.
            central=actor_count*(median(rates)+rates[-1])/2 if rates else prior
            low=min([central]+[v['seconds']*size.get('min_actors',actor_count)/
                              v.get('max_actors',v['actors']) for v in history])
            high=max([central]+[v['seconds']*size.get('max_actors',actor_count)/
                                v.get('min_actors',v['actors']) for v in history])
            result[key]=dict(seconds=central,elapsed=elapsed,low=low,high=high,
                             observations=list(history),**size)
            # Only the first unfinished task of this kind can own active time.
            baseline=totals[-1]
    return result


def _active(s, rows, seconds):
    """Extrapolate an advancing counter for at most one fresh polling interval."""
    last = rows[-1]
    lag = s['now']-last['at']
    if (seconds > 0 and s['grant'].get('corrected') and last.get('grant',{}).get('corrected')
            and 0 <= lag <= 210):
        return seconds+lag
    return max(0.,seconds)


def closeout(s, rows):
    """Infer the serial release tail without opening any study or report files.

    The catalogue counter also includes four early anchor replays. Sample its
    baseline immediately before the first publication, after those replays.
    Distinct receipt intervals are essential for identifying individual costs.
    """
    rows=[r for r in rows if r['at']<=s['now']]
    if not rows or 'review/package' in s['done']:
        return {}
    stamps=[r['at'] for r in rows]
    volumes=sizes(rows)
    done=s['done']
    result={}
    summary_costs=[]
    summary_rates=[]
    actors=sum(volumes.get(st,{}).get('actors',ROSTERS[st]) for st in STUDIES)

    for name,kind in (('publication','publish'),('catalogue','catalogue')):
        totals=[r.get('worker_seconds',{}).get(kind,0) for r in rows]
        if any(b<a for a,b in zip(totals,totals[1:])):
            continue
        base=0.
        if kind=='catalogue':
            first=done.get('publication/Final')
            anchors=[done.get('anchor/'+parent) for parent in ('Living','Fast','Living2','Mix2')]
            if not first or not all(anchors):
                continue
            pos=bisect_left(stamps,first)-1
            if pos<0 or stamps[pos]<max(anchors):
                continue
            base=totals[pos]
        elif totals[0]!=0:
            continue
        history=[]
        for st in STUDIES:
            key=name+'/'+st
            size=volumes.get(st,dict(actors=ROSTERS[st],basis='provisional'))
            if key in done:
                pos=bisect_left(stamps,done[key])
                # A receipt can be newer than the counters. Never price two
                # stages from the same increment or use a partial duration.
                if (pos>=len(rows) or stamps[pos]-done[key]>600 or totals[pos]<=base
                        or (kind=='catalogue' and done.get('publication/'+st,0)>done[key])):
                    break
                duration=totals[pos]-base
                history.append(dict(stage=st,seconds=duration,**size))
                if kind=='publish':
                    summary_costs.append(duration)
                    summary_rates.append(duration/size['actors'])
                base=totals[pos]
                continue
            if not history:
                break
            # Publications recheck each participant. Catalogue updates are
            # short fixed operations, unlike the initial anchor simulations.
            prices=[v['seconds']*(size['actors']/v['actors'] if kind=='publish' else 1.)
                    for v in history]
            central=(median(prices)+prices[-1])/2
            result[key]=dict(seconds=central,low=min(prices),high=max(prices),
                             elapsed=_active(s,rows,totals[-1]-base),
                             observations=list(history),**size)
            if kind=='publish':
                summary_costs.append(central)
            base=totals[-1]

    # The first package has no direct historical match. Its four summary()
    # calls repeat publication checks. Price the 170 curve replays separately
    # at one observed check rate per equivalent volume of candidate rows.
    # Reading parent data adds work, but lacks the full confirmation statistics.
    # The slow scenario includes a second set of rows or full rendering costs.
    if summary_rates:
        rate=median(summary_rates)
        summaries=sum(summary_costs)+(len(STUDIES)-len(summary_costs))*median(summary_costs)
        equivalents=510*(144+352)/(3*352)
        curves=equivalents*rate
        latest=rows[-1].get('worker_seconds',{})
        costly=max(2*equivalents*max(summary_rates),latest.get('report',0))
        result['review/package']=dict(
            actors=actors,seconds=summaries+curves,low=min(summaries,actors*min(summary_rates)),
            high=max(summaries,actors*max(summary_rates))+costly,
            elapsed=_active(s,rows,latest.get('report-end',0)),
            observations=[],basis='workload proxy',summaries=summaries,curves=curves)
    return result
