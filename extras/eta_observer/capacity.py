"""Timestamped, passive allocation samples. No decision or receipt contents."""
from collections import defaultdict
import time

from . import observe

VERSION = 'eta-v3.2.1'
SAMPLE_FORMATS = {'eta-v3.1','eta-v3.1.1','eta-v3.1.2','eta-v3.1.3','eta-v3.2',VERSION}
PRIVATE_DONE = 'Panel scored privately, awaiting verified package'
PANEL = 36288
DIAGNOSTIC = 8448
PER_BATCH = 16
GAP = 100.  # one missed minute leaves a gap, never interpolated through
HORIZONS = (15,30,60)


def sample(src, clock=time.time):
    # Each process gets a fresh mount namespace. A read racing two atomic
    # publications is unknown for this sample, not an idle machine.
    g=observe.load(src/'rl-correction-local/grant.json',{})
    p=observe.presentation(src/'rl-presentation-local', clock())
    now=clock()
    d=p['panel']
    ep=p['endpoint']
    phase='diagnostic' if p['drain'] else 'panel'
    current=ep if p['drain'] else d
    issue=None
    owner=d.get('owner') or []
    fields=['corrected','supplementary','visual','generic','critic_requested']
    counts=[g.get(k,0) for k in fields]
    if any(type(x)!=int or not 0<=x<=21 for x in counts) or sum(counts)>21:
        issue='invalid grant'
    elif g.get('generic') or g.get('generic_budget') or d.get('generic'):
        issue='unexpected generic HPO'
    elif not all(0<=now-x.get('at',0)<15 for x in (g,d,current)):
        issue='dispatcher heartbeat stale or future'
    elif (not g.get('epoch') or d.get('epoch')!=g['epoch'] or not owner
          or owner[0]!=g.get('pid') or current.get('active')!=counts[1]):
        issue='owner or allocation transition'
    elif d.get('mode','presentation')!='presentation' or current.get('active',0) is None:
        issue='dispatcher hold'
    private=(not issue and phase=='panel' and p.get('concurrent') and
             d.get('reason')==PRIVATE_DONE and not d['active'] and not p['veto'])
    limit=ep.get('slots') if p['drain'] else d.get('residual')
    if limit is not None and (type(limit)!=int or not 0<=limit<=(8 if p['drain'] else 21)):
        issue='invalid dispatcher limit'
        limit=None
    verified=p.get('verified_at',0)
    published=p.get('status_mtime',0)
    valid=0<p['refresh']<=verified<=published<=now
    from .follow import scoring_stop
    from .diagnostic import group, normal_restore, admission_hold
    batches=ep.get('done')
    usable=(not issue and phase=='diagnostic' and ep.get('registration') and
            not p['invalid'] and group(ep)>=0 and not admission_hold(p,now) and
            normal_restore(p) and p['restore']<=ep.get('at',0)<=now and ep.get('at',0)<scoring_stop(p))

    return dict(at=now,version=VERSION,grant_at=g.get('at'),epoch=g.get('epoch'),
                heartbeat=d.get('at'),issue=issue,phase=phase,
                workers=None if issue else counts[1],total=None if issue else sum(counts),
                protected=g.get('corrected'),residual=limit,private_at=d['at'] if private else None,
                panel=p['count'] if valid else None,start=p['refresh'],verified_at=verified,
                status_mtime=published,cohorts=p['cohorts'],
                scope=p['scope'],registration=ep.get('registration'),panel_registration=d.get('registration'),
                diagnostic_at=ep.get('at'),diagnostic=(batches*16 if type(batches)==int and usable else None),
                stage=current.get('stage'),drain=p['drain'],restore=p['restore'])


def exposure(samples, start, end, column='workers', phase=None):
    """Trapezoid over witnessed intervals plus within-interval sensitivity cases."""
    mean=lo=hi=covered=0.
    for a,b in zip(samples,samples[1:]):
        if b['at']<=start or a['at']>=end:
            continue
        dt=b['at']-a['at']
        x,y=a.get(column),b.get(column)
        if (not 0<dt<=GAP or a.get('epoch')!=b.get('epoch') or x is None or y is None
                or a.get('scope')!=b.get('scope') or (phase and (a['phase']!=phase or b['phase']!=phase))):
            continue
        left=max(start,a['at'])
        right=min(end,b['at'])
        t=right-left
        if t<=0:
            continue
        u=x+(y-x)*(left-a['at'])/dt
        v=x+(y-x)*(right-a['at'])/dt
        covered+=t
        mean+=t*(u+v)/2
        lo+=t*min(x,y)
        hi+=t*max(x,y)
    return dict(seconds=mean, low=lo, high=hi, coverage=covered/max(.001,end-start))


def occupancy(samples, peers):
    groups=defaultdict(list)
    for record in peers.values():
        for end,delta,seconds in record['samples']:
            if seconds<60 or not samples or end>samples[-1]['at'] or end<samples[0]['at']:
                continue
            m=exposure(samples,end-seconds,end,'total')
            if m['coverage']>=.99:
                groups[record['kind'],int(end//300)].append(
                    (m['seconds']/(m['coverage']*seconds),delta/seconds,seconds))
    return [tuple([key[0]]+[sum(col)/len(col) for col in zip(*rows)])
            for key,rows in sorted(groups.items())]


def comparable(samples, phase, scope=None, registration=None):
    """Isolate diagnostic observations by immutable handoff and enrollment.

    A pre-3.2 series lacking a scope can describe its own history. Never let
    that series certify a handoff or bridge an allocation discontinuity.
    """
    if phase!='diagnostic':
        return samples
    return [s for s in samples if not s.get('issue') and s.get('scope')==scope and
            (not scope or registration and s.get('registration')==registration)]


def windows(samples, phase, now):
    """Retain first sightings only. No fitting on a later generation of a page."""
    out=[]
    for r in samples:
        if r['at']>now or r.get(phase) is None:
            continue
        if phase=='panel':
            left,right=r['start'],r['verified_at']
        else:
            left=right=r.get('diagnostic_at')
        if (left is None or right is None or not 0<=left<=right<=r['at']
                or type(r[phase]) is not int or r[phase]%16
                or not 0<=r[phase]<=(PANEL if phase=='panel' else DIAGNOSTIC)):

            continue
        if out and (left<=out[-1][0] or right<out[-1][1] or r[phase]<out[-1][2]):
            continue
        out.append((left,right,r[phase],r['at']))
    return out


def service(samples, seen, phase):
    """Fit only aligned windows with adequate load coverage. Report sensitivity separately."""
    usable=[]
    prev=None
    for left,right,count,_ in seen:
        if prev:
            a,b,old=prev
            if left<=b:
                continue
            if count-old>=8*PER_BATCH and right-a<=2400:
                mid=exposure(samples,(a+b)/2,(left+right)/2,phase=phase)
                early=exposure(samples,b,left,phase=phase)
                late=exposure(samples,a,right,phase=phase)
                n=(count-old)/PER_BATCH
                unit=mid['seconds']/n
                if min(mid['coverage'],early['coverage'],late['coverage'])>.89 and 1<=unit<=60:
                    usable.append((n,unit,early['low']/n,late['high']/n,mid['coverage'],count,old))
        prev=left,right,count
    if not usable:
        return {}
    def estimate(rows):
        n=sum(x[0] for x in rows)
        unit,low,high,cov=[sum(x[0]*x[j] for x in rows)/n for j in range(1,5)]
        return dict(unit=unit,low=max(1,min(unit*.9,low)),high=max(unit*1.1,high),
                    coverage=cov,batches=int(n),intervals=len(rows))
    recent=usable[-6:]
    fit=estimate(recent)
    if phase=='panel':
        from .follow import COHORTS
        groups={}
        lower=0
        for index,actors in enumerate(COHORTS):
            upper=lower+actors*28*PER_BATCH
            rows=[r for r in usable if lower<=r[-1]<r[-2]<=upper]
            if len(rows)>=2:
                groups[str(index)]=estimate(rows[-4:])
            lower=upper
        fit['cohort_costs']=groups
    return fit


def legacy_private(old):
    """Earliest evidence available in this v3.1 issue, never inferred from idleness."""
    info=old.get('capacity',{})
    beat=info.get('heartbeat')
    if (old.get('model_version')=='eta-v3.1' and beat and not info.get('issue')
            and info.get('current')==0 and info.get('epoch')
            and beat<=old['at']<=old.get('issued_at',old['at'])
            and 'Panel status · '+PRIVATE_DONE in old.get('warnings',())):
        return beat


def private_completion(samples,history,now):
    """Earliest confirmed upper bound, using only evidence available by now."""
    private=min((r['private_at'] for r in samples
                 if r.get('version') in SAMPLE_FORMATS and r.get('private_at')
                 and 0<r['private_at']<=r['at']<=now and not r.get('issue')
                 and r.get('phase')=='panel' and r.get('workers')==0),default=None)
    for row in history:
        if not row['at']<=row.get('issued_at',row['at'])<=now:
            continue
        beat=legacy_private(row)
        if row.get('model_version') in ('eta-v3.1.1','eta-v3.1.2','eta-v3.1.3','eta-v3.2',VERSION):
            # The retained private bound is distinct from a dashboard-only
            # scored_at. A sampling window may age out sooner than its issues.
            beat=row.get('capacity',{}).get('private_seen_at')
        if beat and 0<beat<=row['at']:
            private=min(private or beat,beat)
    return private


def prepare(s, samples, cache, history=()):
    """Join only evidence already available as of this forecast origin."""
    now,p=s['now'],s['after']
    samples=[v for v in samples if v['at']<=now and v.get('version') in SAMPLE_FORMATS]
    latest=samples[-1] if samples else {}
    if p.get('concurrent') and (not latest or now-latest['at']>=15):
        latest=dict(latest,issue='allocation sample missing or stale',workers=None)
    s['occupancy_samples']=occupancy(samples[-90:],cache.get('career_rates',{}))
    p['sample_issue']=latest.get('issue')
    p['observed_active']=latest.get('workers')
    # An empty queue reported by the dispatcher can precede publication.
    # A dashboard-only history establishes an upper bound, never an exact finish.
    panel_id=p.get('panel_registration')
    if panel_id:
        samples=[v for v in samples if v.get('panel_registration') in (None,panel_id)]
        history=[r for r in history if r.get('capacity',{}).get('panel_registration') in (None,panel_id)]
    private=private_completion(samples,history,now)
    pages=windows(samples,'panel',now)
    dashboard=next((r for r in pages if r[2]==PANEL),None)
    upper=dashboard[1] if dashboard else None
    bounds=[v for v in (private,upper,p.get('drain')) if v and v<=now]
    if bounds:
        p['scored_at']=min(bounds)
        p['score_source']=('dispatcher' if p['scored_at']==private else
                           'dashboard verification' if p['scored_at']==upper else 'drain')
    info=dict(phase=latest.get('phase'),private_seen_at=private,panel_registration=panel_id,
              first_full_page_at=dashboard[3] if dashboard else None,load_windows=len(s['occupancy_samples']),epoch=latest.get('epoch'),
              current=latest.get('workers'),residual=latest.get('residual'),
              sample_at=latest.get('at'),heartbeat=latest.get('heartbeat'),
              issue=p['sample_issue'],start=p['refresh'],verified_at=p.get('verified_at'),
              dashboard_file_at=p.get('status_mtime'),direct=p['count'])
    for phase in ('panel','diagnostic'):
        ep=p.get('endpoint',{})
        scope=p.get('scope')
        reg=ep.get('registration')
        current=comparable(samples,phase,scope,reg)
        seen=windows(current,phase,now)
        fit=service(current[-100:],seen[-72:],phase)
        if fit:
            p[phase+'_unit']=fit['unit']
            p[phase+'_fit']=fit
        info[phase+'_fit']=fit
        if phase=='diagnostic':
            info.update(scope=scope,registration=reg)
            n=ep.get('done')
            if seen and type(n) is int and n*16<seen[-1][2]:
                p['diagnostic_issue']='Regressing diagnostic counter'
            if (seen and seen[-1][2]==DIAGNOSTIC and n==528 and not p.get('sample_issue')
                    and not p.get('diagnostic_issue') and (scope or not p.get('drain'))):
                p['diagnostic_scored_at']=next(r[0] for r in seen if r[2]==DIAGNOSTIC)
            continue
        p['published_at']=None
        if not seen or seen[-1][:3]!=(p['refresh'],p.get('verified_at'),p['count']):
            if p['count'] is not None and ('verified_at' in p or p.get('concurrent')):
                p['count']=None
                info['direct']=None
                info['publication_issue']='No contemporaneous verified count'
            continue
        start,verified,count,first=seen[-1]
        p['published_at']=first
        info['first_observed_at']=first
        deadline=(start+verified)/2
        work=exposure(samples,deadline,now,phase=phase)
        info['since_count']=work
        # Never advance the official counter. This estimate is a scheduling input only.
        p['estimated_count']=count
        if work['coverage']>.89 and now-start<1500 and not p['drain'] and count<PANEL:
            unit=p.get('panel_unit',4.02*3600/2268+1.5)
            p['estimated_count']=min(PANEL-PER_BATCH,count+int(work['seconds']/unit)*PER_BATCH)
        info['estimated_count']=p['estimated_count']
        info['exposure_ok']=work['coverage']>.89
        if work['coverage']<=.89:
            info['estimated_count']=None
    # This describes computational progress only. Do not change dashboard
    # counts, training-rate observations, verification or release predicates.
    if private:
        p['estimated_count']=info['estimated_count']=PANEL
    s['capacity']=info
