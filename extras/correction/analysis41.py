"""Descriptive trajectory and paired interaction statistics for the registered panels."""
from collections import defaultdict
from statistics import mean, pstdev
from .contracts import SEEDS, START, END
from .provenance import check

def _series(xs):
    ages=sorted(xs)
    lo,hi=ages[0],ages[-1]
    worst=max(xs[a]-xs[b] for a in ages for b in ages if b>=a)
    trough=min(ages,key=xs.get)
    area=sum((b-a)*(xs[a]+xs[b])/2 for a,b in zip(ages,ages[1:]))
    return dict(peak_age=max(ages,key=xs.get),loss=max(xs.values())-xs[hi],
                drawdown=worst,recovered_from_minimum=xs[hi]-xs[trough],
                last_four_sd=pstdev(xs[a] for a in ages[-4:]) if len(ages)>=4 else None,
                normalized_auc=area/(hi-lo) if hi>lo else None)

def stability(rows):
    groups=defaultdict(lambda:defaultdict(dict))
    baseline={}
    for r in rows:
        for source,parent in [('rate','parent_rate'),('historical_rate','historical_parent_rate')]:
            if r[source] is None:continue
            k=r['career'],r['split'],r['metres'],r['tier'],source
            a=r['age'];seed=r['seed']
            if seed in groups[k][a]:raise ValueError('duplicate seed in curve')
            groups[k][a][seed]=r[source]
            if r.get(parent) is not None:
                check(baseline.setdefault(k,r[parent]),r[parent],'same frozen parent on all ages')
    result=[];individual=[]
    for k,h in sorted(groups.items()):
        ages=sorted(a for a,z in h.items() if set(z)==set(SEEDS))
        if not ages:continue
        base=baseline.get(k)
        series={a:mean(h[a].values()) for a in ages}
        common=dict(career=k[0],panel=k[1],metres=k[2],tier=k[3],source=k[4],
                    first=ages[0],last=ages[-1],points=len(ages),parent_rate=base)
        per=[]
        for seed in (*SEEDS,'mean'):
            z=series if seed=='mean' else {a:h[a][seed] for a in ages}
            trained=_series(z)
            full=_series({0:base,**z}) if base is not None else {}
            item=dict(**common,seed=seed,trained_loss=trained['loss'],including_parent_loss=full.get('loss'),
                      peak_age=trained['peak_age'],peak_including_parent_age=full.get('peak_age'),
                      normalized_auc=full.get('normalized_auc'),trained_auc=trained['normalized_auc'],
                      drawdown=trained['drawdown'],final_four_sd=trained['last_four_sd'],
                      recovered_from_minimum=trained['recovered_from_minimum'],
                      half_to_end_change=z[END]-z[START] if START in z and END in z else None,
                      final_rate=z[ages[-1]])
            if seed!='mean':
                per.append(item)
                individual.append(item)
        result.append(dict(**item,peak_of_mean_age=item['peak_age'],peak_of_mean_loss=item['trained_loss'],
                           mean_of_seed_losses=mean(t['trained_loss'] for t in per),
                           mean_of_seed_losses_including_parent=mean(t['including_parent_loss'] for t in per) if base is not None else None,
                           mean_rate=item['final_rate']))
    return result,individual

def summarize_effects(items):
    by=defaultdict(dict)
    obs=[]
    for r in items.values():
        if not -2<=r['completion']<=2 or not all(-2<=v<=2 for v in r['completion_ci']):
            raise ValueError('interaction outside the completion difference-of-differences bounds')
        ref=r.get('reference',64)
        k=r['parent'],r['width'],ref,r['distance'],r['tier']
        if r['seed'] in by[k]:raise ValueError('duplicate seed contrast')
        by[k][r['seed']]=r
        ci=r['speed_ci'] or [None,None]
        obs.append(dict(parent=k[0],width=k[1],reference=k[2],metres=k[3],tier=k[4],seed=r['seed'],
                        races=r['races'],completion=r['completion'],completion_lo=r['completion_ci'][0],
                        completion_hi=r['completion_ci'][1],joint=r['joint'],speed=r['speed'],
                        speed_lo=ci[0],speed_hi=ci[1]))
    aggregate=[]
    for (p,w,ref,n,t),samples in sorted(by.items()):
        check(set(samples),set(SEEDS),'paired seeds')
        r=[samples[s] for s in SEEDS]
        speeds=[q['speed'] for q in r if q['speed'] is not None]
        aggregate.append(dict(parent=p,width=w,reference=ref,metres=n,tier=t,
            completion=mean(q['completion'] for q in r),completion_seeds=len(r),
            speed=mean(speeds) if len(speeds)==len(SEEDS) else None,speed_seeds=len(speeds),
            joint_min=min(q['joint'] for q in r),joint_max=max(q['joint'] for q in r)))
    return obs,aggregate
