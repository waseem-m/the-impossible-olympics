"""Infer serial study costs from existing status counters and receipt timestamps.

Counts are estimates. No enrolment, roster, timing log or scientific payload
is opened. These two task kinds are serial within and across studies.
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
            elapsed=totals[-1]-baseline
            if elapsed and s['grant'].get('corrected') and rows[-1].get('grant',{}).get('corrected'):
                # Extend a live clock only through a fresh observation gap.
                lag=s['now']-stamps[-1]
                if 0<=lag<=210:
                    elapsed+=lag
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
