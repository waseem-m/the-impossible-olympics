"""Infer serial study costs from existing status counters and receipt timestamps.

Counts are estimates. No enrolment, roster, timing log or scientific payload
is opened. Timing inputs come from bounded, aggregate operational records.
"""
from bisect import bisect_left
from math import isfinite
from statistics import median

from .graph import PARENTS, ROSTERS, STUDIES, TIMES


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
                    and 0<r['at']-prev['at']<=600 and n>0
                    and r['completed_tasks']>=prev['completed_tasks']):
                # Include all completions as a conservative upper bound.
                delta=r['completed_tasks']-prev['completed_tasks']
                lower=(n+2)//3
                upper=max(lower,(n+delta)//3)
                out[st]=dict(min_actors=lower,max_actors=upper,actors=round((lower+upper)/2),
                             basis='first sealed interval')
            else:
                out[st]=dict(actors=max(ROSTERS[st],(n+2)//3),basis='provisional')
        prev=r
    return out


def _warn(s, text):
    warnings=s.setdefault('timing_warnings',[])
    if text not in warnings:
        warnings.append(text)


def _lost(s, key):
    missing=s.setdefault('unpriced',[])
    if key not in missing:
        missing.append(key)
        _warn(s, key+' · no supported timing remains. Projection unavailable.')


def _series(rows, kind, cache=None):
    """The producer omits unused kinds. Disappearance after first use is a gap."""
    values=[]
    seen=(cache if cache is not None else {}).setdefault('first_seen',{})
    for r in rows:
        counters=r.get('worker_seconds')
        value=None
        if isinstance(counters,dict):
            if kind in counters:
                seen[kind]=min(seen.get(kind,r['at']),r['at'])
            value=counters.get(kind,None if kind in seen and seen[kind]<=r['at'] else 0)
        values.append(value if type(value) in (int,float) and isfinite(value) and value>=0 else None)
    return values


def _defect(rows, values, start, end):
    """Validate every edge. Two good endpoints cannot certify their interior."""
    if start is None or start>end:
        return 'missing baseline'
    if values[start] is None:
        return 'missing counter'
    for i in range(start+1,end+1):
        if values[i] is None:
            return 'missing counter'
        if not 0<rows[i]['at']-rows[i-1]['at']<=600:
            return 'status gap'
        if values[i]<values[i-1]:
            return 'counter reset'
        if rows[i].get('blocked') or rows[i].get('health') is False:
            return 'interrupted attempt'


def _baseline(values):
    # Ignore gaps strictly before work begins, but never pick a zero reached
    # by resetting a previously positive counter.
    start=None
    for i,v in enumerate(values):
        if v:
            break
        if v==0:
            start=i
    return start


def _fresh(s,rows):
    return (len(rows)>=2 and 0<=s['now']-rows[-1]['at']<=210 and
            0<rows[-1]['at']-rows[-2]['at']<=210 and
            s['grant'].get('corrected',0)>0 and s['grant'].get('healthy',True) and
            s['now']-s['grant'].get('at',s['now'])<=120 and
            all(r.get('grant',{}).get('corrected',0)>0 and not r.get('blocked')
                and r.get('health',True) for r in rows[-2:]))


def _record_receipts(s,*names):
    """Remember withdrawal time even when no status or price is available."""
    cache=s.setdefault('timing_cache',{})
    breaks=cache.setdefault('restarts',{})
    latest=cache.setdefault('last_receipts',{})
    for name in names:
        for stage in (('package',) if name=='review' else STUDIES):
            key=name+'/'+stage
            current=s['done'].get(key)
            # A retained price belongs to the original attempt. Compare with
            # the latest receipt separately so a second withdrawal also counts.
            old=cache.get(name,{}).get(key)
            prior=latest.get(key,old['receipt'] if old and old['asof']<=s['now'] else None)
            if (key in s.get('receipt_breaks',()) or
                    prior is not None and prior!=current or
                    # Older caches used the last status, which may predate withdrawal.
                    key in breaks and key not in latest):
                breaks[key]=max(s['now'],breaks.get(key,s['now']))
            latest[key]=current


def _service(s,rows,values,start,key,kind):
    """Never extrapolate a flat aggregate or carry credit over an interruption."""
    cutoff=s['timing_cache']['restarts'].get(key)
    if cutoff is not None:
        # A delayed status can include the whole previous attempt. Neither a
        # tied timestamp nor an inferred zero establishes the retry baseline.
        start=next((i for i in range(start or 0,len(rows))
                    if rows[i]['at']>cutoff and values[i] is not None
                    and kind in rows[i]['worker_seconds']
                    and not rows[i].get('blocked') and rows[i].get('health',True)),None)
        if start is None:
            return 0.,'missing post-withdrawal baseline'
    issue=_defect(rows,values,start,len(rows)-1)
    if issue:
        # Only the uninterrupted suffix after a known interruption can be
        # service for a new attempt. Requiring a new baseline loses at most
        # one sample and avoids reviving service on a stale restart.
        if start is None or start>=len(rows)-1 or values[-1] is None:
            return 0.,issue
        floor=start
        start=len(rows)-1
        while start>floor and not _defect(rows,values,start-1,start):
            prior=rows[start-1]
            if prior.get('blocked') or prior.get('health') is False:
                break
            start-=1
    seconds=values[-1]-values[start]
    if seconds>0:
        _warn(s,f'{key} · aggregate time may include failed attempts. Late case allows a fresh attempt.')
        if _fresh(s,rows) and values[-1]>values[-2]:
            seconds+=s['now']-rows[-1]['at']
    return seconds,issue


def _wave(s,rows):
    """Bound optimistic in-flight credit to one identifiable confirmation wave."""
    s.pop('active_wave',None)
    if not _fresh(s,rows):
        return
    a,b=rows[-2:]
    grant=s['grant']
    n=grant['corrected']
    if (type(n) is not int or not 1<=n<=21 or grant.get('at',s['now'])>s['now']+5
            or any(r['grant']['corrected']!=n or
                   any(r['grant'].get(k)!=grant.get(k) for k in ('epoch','pid')
                       if k in r['grant']) for r in (a,b))):
        return
    def open_blocks(r):
        return {st:p['blocks'] for st,p in r.get('workload',{}).items()
                if st in STUDIES and p.get('sealed') and p['blocks']>0}
    blocks=open_blocks(b)
    if len(blocks)!=1 or open_blocks(a)!=blocks:
        return
    stage,left=next(iter(blocks.items()))
    if s.get('blocks',{}).get(stage)!=left or 'seal/'+stage not in s['done']:
        return
    before,after=_series([a,b],'confirm')
    count=min(n,left)
    if ('confirm' not in (a.get('worker_seconds') or {}) or None in (before,after) or
            not 0<after-before<=count*(b['at']-a['at']+1)):
        return
    unit=s.get('times',{}).get('confirm',TIMES['confirm'])
    s['active_wave']=dict(stage=stage,count=count,seconds=min(.9*unit,(after-before)/count))


def _fit(history,size,per_actor):
    """Use clean observations only, including uncertainty on both roster sizes."""
    def rates(target,source):
        return [v['seconds']*size.get(target,size['actors'])/v.get(source,v['actors'])
                if per_actor else v['seconds'] for v in history]
    costs=rates('actors','actors')
    return dict(seconds=(median(costs)+costs[-1])/2,
                low=min(rates('min_actors','max_actors')),
                high=max(rates('max_actors','min_actors')))


def _models(s,rows,name,kind,prior,volumes,result):
    """Recover distinct complete segments, retaining learned prices across gaps.

    The first status after a receipt also starts the following interval. A bad
    interval discards its own observation only. A receipt with no closing sample
    removes work from the graph but keeps its forecast cost in the package.
    """
    done=s['done']
    times=[r['at'] for r in rows]
    cache=s.setdefault('timing_cache',{})
    values=_series(rows,kind,cache)
    end=len(rows)-1
    keys=[name+'/'+st for st in STUDIES]
    saved=cache.setdefault(name,{})
    breaks=cache.setdefault('restarts',{})
    history=[]
    models={}
    first=True
    issues=[]
    start=_baseline(values)
    if kind=='catalogue':
        # Exclude the initial four anchor simulations.
        anchors=[done.get('anchor/'+p) for p in ('Living',*PARENTS)]
        j=bisect_left(times,done.get('publication/Final',s['now']+1))-1
        start=j if j>=0 and all(anchors) and times[j]>=max(anchors) else None
    positions={k:bisect_left(times,done[k]) for k in keys if k in done}
    for st,key in zip(STUDIES,keys):
        size=volumes.get(st,dict(actors=ROSTERS[st],basis='provisional'))
        issue=None
        elapsed=0.
        old=saved.get(key)
        if old and old['asof']>s['now']:
            old=None
        if key in positions:
            pos=positions[key]
            if pos>end:
                issue='receipt ahead of status'
            elif list(positions.values()).count(pos)>1:
                issue='multiple receipts in one interval'
            elif pos==0 or times[pos]-done[key]>600 or start is None or start>=pos:
                issue='missing baseline'
            elif kind=='catalogue' and not 0<done.get('publication/'+st,0)<=done[key]:
                issue='inconsistent publication'
            elif key in breaks:
                issue='changed receipt'
            else:
                issue=_defect(rows,values,start,pos)
                if not issue and values[pos]<=values[start]:
                    issue='no counter advance'
            if not issue:
                old=saved[key]=dict(stage=st,seconds=values[pos]-values[start],asof=times[pos],
                                    receipt=done[key],**size)
            start=pos if pos<=end and key not in breaks else None
        elif first:
            first=False
            if key in breaks:
                issue='changed receipt'
            if (not any(k in positions for k in keys[keys.index(key)+1:]) and
                    (kind!='catalogue' or 'publication/Final' in done)
                    and 'receipt ahead of status' not in issues):
                # Several withdrawals may share one counter. A replacement
                # receipt still bounds the service used to restore its task.
                if key in breaks and positions:
                    start=max(start or 0,max(positions.values()))
                elapsed,problem=_service(s,rows,values,start,key,kind)
                issue=problem or issue
            start=None
        if issue:
            issues.append(issue)
            _warn(s,f'{key} · {issue}.')
        if old:
            history.append(old)
            if key in positions:
                models[key]=old
                continue
            # A withdrawn marker restores work, not the right to credit old service.
            model=dict(**_fit([old],size,kind!='catalogue'),**size,asof=old['asof'])
        elif history:
            model=dict(**_fit(history,size,kind!='catalogue'),**size,
                       asof=max(v['asof'] for v in history))
        elif issues and set(issues)!={'receipt ahead of status'}:
            if key not in done:
                _lost(s,key)
            continue
        else:
            model=dict(seconds=prior,low=prior,high=prior,asof=None,**size)
            model['basis']='cold start'
        model.update(elapsed=elapsed,fresh_attempt=elapsed>0,observations=list(history),
                     retained=bool(issues),age=s['now']-model['asof'] if history else None)
        models[key]=model
        if key not in done:
            result[key]=model
    if first and start is not None:
        # A counter can regress even after the last receipt.
        problem=_defect(rows,values,start,end)
        if problem:
            issues.append(problem)
            _warn(s,f'{name} · {problem} after last receipt.')
    if issues and history:
        age=s['now']-max(v['asof'] for v in history)
        _warn(s,f'{name} · retaining clean timings. Last supported observation {age:.0f}s ago.')
    if not history and not issues and not first:
        _warn(s,f'{name} · cold start. Provisional timing only.')
    return models,history,issues


def _volumes(s,rows):
    # A bounded timeline may lose the seal. Never recompute the full roster
    # from the smaller outstanding block count in a later snapshot.
    cached=s.setdefault('timing_cache',{}).setdefault('volumes',{})
    for st,size in sizes(rows).items():
        if st not in cached or size['basis']=='first sealed interval' and 'min_actors' not in cached[st]:
            cached[st]=size
    return cached


def infer(s,rows):
    _record_receipts(s,'seal','complete')
    rows=[r for r in rows if r['at']<=s['now']]
    result={}
    _wave(s,rows)
    if rows:
        volumes=_volumes(s,rows)
        for name,prior in [('seal',90.),('complete',240.)]:
            _models(s,rows,name,name,prior,volumes,result)
    return result


def closeout(s,rows):
    """Keep completed summary costs separate from remaining publication work."""
    _record_receipts(s,'publication','catalogue','review')
    rows=[r for r in rows if r['at']<=s['now']]
    if not rows or 'review/package' in s['done']:
        return {}
    result={}
    volumes=_volumes(s,rows)
    models,history,issues=_models(s,rows,'publication','publish',180.,volumes,result)
    _models(s,rows,'catalogue','catalogue',TIMES['catalogue'],volumes,result)
    if not history:
        if issues and set(issues)!={'receipt ahead of status'}:
            _lost(s,'review/package')
        else:
            _warn(s,'review/package · cold start. Provisional timing only.')
        return result

    # The first package repeats the four publications then checks the evidence
    # behind 170 curves. Never replace a delayed summary by the raw median.
    rates=[v['seconds']/v['actors'] for v in history]
    fastest=min(v['seconds']/v.get('max_actors',v['actors']) for v in history)
    slowest=max(v['seconds']/v.get('min_actors',v['actors']) for v in history)
    sizes_all=[volumes.get(st,dict(actors=ROSTERS[st])) for st in STUDIES]
    actors=sum(size['actors'] for size in sizes_all)
    small=sum(size.get('min_actors',size['actors']) for size in sizes_all)
    large=sum(size.get('max_actors',size['actors']) for size in sizes_all)
    summaries=sum(models['publication/'+st]['seconds'] if 'publication/'+st in models
                  else _fit(history,size,True)['seconds'] for st,size in zip(STUDIES,sizes_all))
    equivalents=510*(144+352)/(3*352)
    curves=equivalents*median(rates)
    cache=s['timing_cache']
    rendering=max((v for v in _series(rows,'report') if v is not None),default=0)
    cache['rendering']=max(rendering,cache.get('rendering',0))
    costly=max(2*equivalents*slowest,cache['rendering'])
    values=_series(rows,'report-end',cache)
    elapsed,problem=_service(s,rows,values,_baseline(values),'review/package','report-end')
    if problem:
        _warn(s,f'review/package · {problem}. Earlier attempt time excluded.')
    asof=max(v['asof'] for v in history)
    result['review/package']=dict(
        actors=actors,seconds=summaries+curves,low=min(summaries,small*fastest),
        high=max(summaries,large*slowest)+costly,elapsed=elapsed,fresh_attempt=elapsed>0,
        observations=[],basis='workload proxy',summaries=summaries,curves=curves,
        retained=bool(issues),asof=asof,age=s['now']-asof)
    return result
