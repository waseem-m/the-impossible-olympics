"""Project private scoring in residual slots. Never project a scientific release here."""
from .capacity import HORIZONS, PANEL
from .follow import COHORTS, scoring_stop


def service(p, cohort, factor):
    fit=p.get('panel_fit',{})
    local=fit.get('cohort_costs',{}).get(str(cohort),fit)
    nominal=local.get('unit',p.get('panel_unit',4.02*3600/2268+1.5))
    if factor==1:
        return nominal
    if factor<1:
        return max(1,min(nominal*factor,local.get('low',nominal)))
    return max(nominal*factor,local.get('high',nominal))


def project(p, now, profile, capacity, factor=1., allow_tail=True):
    """Consume the protected simulation's residual profile, in cohort order.

    A reduction takes effect immediately. The historical cost per committed
    batch includes normal lease and process overhead. Preserve partial service
    credit across holds, but never count a fractional batch as an arrival.
    """
    if p.get('count') is None or not 0<capacity<=21:
        return {}
    count=p['count']
    cutoff=max(0.,scoring_stop(p)-now)
    seed=count if factor>1 or cutoff==0 else p.get('estimated_count',count)
    if not count<=seed<=PANEL or seed%16:
        raise ValueError('Panel prefix')
    projected={}
    load=[]
    used=0.
    elapsed=0.
    done=seed//16
    workers=p.get('observed_active') or 0
    # The current observation follows a dispatcher tick. The target can
    # include yet-to-launch workers, active children can include revocations.
    tick=3.
    horizons=[60*h for h in HORIZONS]
    def advance(stop,n,arrivals=0):
        nonlocal used,elapsed
        if stop<=elapsed:
            return
        # Price the unconstrained finish separately. At the hard stop, seal
        # every later horizon and exclude arrivals exactly at the deadline.
        while horizons and min(horizons[0],cutoff)<=stop:
            when=horizons.pop(0)
            t=min(when,cutoff)-elapsed
            finished=done+(arrivals if stop<=when and stop<cutoff else 0)
            projected[str(when//60)]=(16*finished,(used+n*t)/when)
        end=min(stop,cutoff)
        if n and end>elapsed:
            start=elapsed
            if load and load[-1][1:]==(start,n):
                start=load.pop()[0]
            load.append((start,end,n))
            used+=n*(end-elapsed)
        elapsed=stop

    intervals=list(profile)
    if allow_tail:
        intervals.append((profile[-1][1] if profile else 0.,float('inf'),capacity))
    offset=0
    target=0
    for cohort,n in enumerate(COHORTS):
        target+=n*28
        if done>=target:
            continue
        unit=service(p,cohort,factor)
        active=[]
        paused=[]
        while target>done:
            while offset<len(intervals) and intervals[offset][1]<=elapsed:
                offset+=1
            if offset==len(intervals):
                advance(max(3600.,elapsed),0)
                return result(None,load,projected)
            start,end,room=intervals[offset]
            if start>elapsed or not 0<=room<=capacity:
                raise ValueError('Invalid residual capacity profile')
            if elapsed<3 and p['panel'].get('residual') is not None:
                room=min(room,p['panel']['residual'])
                end=min(end,3.)
            if not room:
                workers=0
                paused.extend(active)
                active.clear()
                advance(end,0)
                continue
            limit=min(room,target-done)
            workers=min(workers,limit)
            if elapsed>=tick:
                workers=min(workers+2,limit)
                tick=elapsed+3
            if workers<limit:
                end=min(end,tick)
            if not workers:
                advance(end,0)
                continue
            # Keep each started batch separate. Partial work on several
            # lanes cannot be combined into an arrival before a cutoff.
            while len(active)>workers:
                paused.append(active.pop())
            while len(active)<workers:
                active.append(paused.pop() if paused else unit)
            stop=min(end,elapsed+min(active))
            dt=stop-elapsed
            active=[r-dt for r in active if r-dt>1e-8]
            arrived=workers-len(active)
            advance(stop,workers,arrived)
            done+=arrived
        workers=0
        tick=elapsed+3
    score=now+elapsed
    advance(max(3600.,elapsed),0)
    return result(score,load,projected)


def result(score,load,projected):
    return dict(score=score,background=load,panel={k:r[0] for k,r in projected.items()},
                workers={k:r[1] for k,r in projected.items()})
