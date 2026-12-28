"""Independent arithmetic from verified starts, before signing or exporting a verdict.

Do not use the contrast, paired, assess or claim emitters here. A consistent
digest or a plausible effect cannot substitute for reconstruction from each row.
"""
from collections import defaultdict
from functools import lru_cache
from itertools import product
from math import isclose, fsum
from statistics import mean

import numpy as np
from scipy.stats import binom, t

from . import contracts as c
from .provenance import check
from finish_line.data import TIERS


def same(actual, expected, label):
    """JSON object equality with finite roundoff tolerance only for real values."""
    if isinstance(expected,dict):
        check(set(actual),set(expected),label)
        for k,v in expected.items():same(actual[k],v,label+'/'+str(k))
    elif isinstance(expected,list):
        check(len(actual),len(expected),label)
        for a,b in zip(actual,expected):same(a,b,label)
    elif isinstance(expected,(float,np.floating)):
        if isinstance(actual,bool) or not isinstance(actual,(int,float)) or not isclose(
                actual,expected,rel_tol=1e-10,abs_tol=1e-12):
            raise ValueError('Rejected '+label)
    else:
        if isinstance(expected,bool) != isinstance(actual,bool):raise ValueError(label)
        check(actual,expected,label)


@lru_cache(maxsize=12)
def draws(n):
    # Cache only the deterministic index plans, never results or source rows.
    return np.random.default_rng(648).integers(n,size=(2000,n)).astype(np.int32)


def interval(xs,alpha=.025):
    if not xs:return None
    values=np.asarray(xs)
    if np.ptp(values)==0:return [float(values[0])]*2
    sample=np.mean(values[draws(len(xs))],axis=1)
    return np.percentile(sample,[50*alpha,100-50*alpha]).tolist()


def speed(r):
    return r['distance']/r['time']


def panels(rows):
    common={}
    answer={}
    for i,by_length in rows.items():
        for n,rr in by_length.items():
            conditions=[(r['key'],r['tier'],r['layout'],r['physics'],r['start'],r['distance']) for r in rr]
            check(conditions,common.setdefault(n,conditions),'shared scenarios')
            check(len({r['key'] for r in rr}),len(rr),'unique starts')
            for tier in TIERS:
                answer[i,n,tier]=[r for r in rr if r['tier']==tier]
    return answer


def rebuild_effects(stage,rs):
    result={}
    for parent in c.ARMS:
        widths=sorted({w for p,w,_ in c.RUNS+(c.NEW if stage=='III' else ()) if p==parent})
        for w,ref in product(widths,widths if stage=='III' else [64]):
            if w<=ref:continue
            for s,n,tier in product(c.SEEDS,(1,2),TIERS):
                ids=[c.label(parent,k,s,a) for k in (w,ref) for a in (c.END,c.START)]
                completion=[];pace=[]
                for block in zip(*(rs[i,n,tier] for i in ids),strict=True):
                    e,h,b,m=block
                    completion.append(int(e['finish'])-int(h['finish'])-int(b['finish'])+int(m['finish']))
                    if all(r['finish'] for r in block):
                        pace.append((speed(e)-speed(h))-(speed(b)-speed(m)))
                row=dict(parent=parent,width=w,seed=s,distance=24*n,tier=tier,races=len(completion),
                         joint=len(pace),completion=mean(completion),completion_ci=interval(completion),
                         speed=mean(pace) if len(pace)>=20 else None,
                         speed_ci=interval(pace) if len(pace)>=20 else None)
                key=f'{parent}-{w}-{s}-{24*n}-{tier}'
                if stage=='III':
                    key=f'{parent}-{w}-{ref}-{s}-{n}-{tier}'
                    row['reference']=ref
                result[key]=row
    check(len(result),72 if stage=='II' else 162,'registered interaction cells')
    return result


def check_means(items,means):
    groups=defaultdict(dict)
    def group(x):return x['parent'],x['width'],x.get('reference',64),x['tier']
    for item in items.values():
        groups[group(item),item['distance']][item['seed']]=item
    check(len(means),len(groups),'interaction means')
    for row in means:
        key=(group(row),row['metres'])
        if key not in groups:raise ValueError('unexpected interaction group')
        vals=groups.pop(key)
        check(set(vals),set(c.SEEDS),'interaction seeds')
        q=list(vals.values())
        pace=[v['speed'] for v in q if v['joint']>=20]
        expected=dict(completion=fsum(v['completion'] for v in q)/3.,completion_seeds=3,
                      speed=fsum(pace)/3. if len(pace)==3 else None,speed_seeds=len(pace),
                      joint_min=min(v['joint'] for v in q),joint_max=max(v['joint'] for v in q))
        same({k:row[k] for k in expected},expected,'interaction mean')


def pair(a,b):
    diffs=[];race=[];x=[];y=[]
    for u,v in zip(a,b,strict=True):
        d=int(u['finish'])-int(v['finish'])
        diffs.append(d)
        if d:race.append(d)
        elif u['finish']:
            race.append(int(u['time']<v['time'])-int(u['time']>v['time']))
            x.append(speed(u));y.append(speed(v))
    gaps=[u-v for u,v in zip(x,y)]
    lo=interval(diffs);pace=interval(gaps)
    supported=len(gaps)>=20
    strict=supported and min(lo[0],pace[0])>=0 and max(lo[0],pace[0])>0
    practical=supported and ((lo[0]>0 and pace[0]>=-.03*float(np.mean(y))) or
                             (pace[0]>0 and lo[0]>=-.05))
    p=binom.sf(diffs.count(1)-1,len(diffs)-diffs.count(0),.5) if any(diffs) else 1.
    z=t.sf(np.mean(gaps)/(np.std(gaps,ddof=1)/len(gaps)**.5),len(gaps)-1) if (
        supported and np.ptp(gaps)>1e-12) else 1.
    return dict(wins=race.count(1),losses=race.count(-1),ties=race.count(0),both_failed=len(a)-len(race),
                finish_change=float(np.mean(diffs)),finish_ci=lo,pace_ci=pace,joint=len(gaps),
                pace_change=float(np.mean(gaps)) if gaps else None,relative_speed=sum(x)/sum(y)-1 if y else None,
                strict_pair=bool(strict),practical_pair=bool(practical),pace_limited=not supported),dict(completion=p,speed=z)


def compare(rs,i,j,n):
    out={}
    for tier in TIERS:
        out[tier],p=pair(rs[i,n,tier],rs[j,n,tier])
        if tier=='ordinary':tests=p
    h=out['hard']
    warn=h['finish_change']<=-.1 or h['finish_ci'][1]<-.05
    retained=out['nominal']['finish_change']>=-.05 and not warn
    return dict(out,hard_warning=warn,retained=retained,strict=retained and out['ordinary']['strict_pair'],
                practical=retained and out['ordinary']['practical_pair']),tests


def short(q):
    a=q['ordinary'];h=q['hard']
    return dict(finish=a['finish_change'],jointly=a['joint'],hard_jointly=h['joint'],hard=h['finish_change'],
                pace_supported=a['joint']>=20,hard_pace_supported=h['joint']>=20,
                paired_speed=a['relative_speed'] if a['joint']>=20 else None,
                hard_speed=h['relative_speed'] if h['joint']>=20 else None,
                **{k:q[k] for k in ('hard_warning','retained','strict','practical')})


def supported(q,adjusted):
    a=q['ordinary']
    return bool(a['joint']>=20 and q['practical'] and (
        (a['finish_ci'][0]>0 and adjusted['completion']<.05) or
        (a['finish_ci'][0]>=-.05 and a['pace_ci'][0]>0 and adjusted['speed']<.05)))


def verify(stage,lock,v,rows_by_id,effects,beat=lambda:None):
    """Rebuild the prespecified family, including controls and deprecated selections."""
    final=stage=='Final'
    ids=set(lock['records'])
    check(set(rows_by_id),ids,'confirmation coverage')
    rs=panels(rows_by_id)
    if stage in ('II','III'):
        rebuilt=rebuild_effects(stage,rs)
        same(effects,rebuilt,'interaction')
        from .analysis41 import summarize_effects
        check_means(rebuilt,summarize_effects(effects)[1])
    lengths=('1','2')
    refs=set(lock['references'])
    if final:refs={i for i in lock['historical'] if not i.startswith('Mix')}
    parents={i:r.get('base_id','Living' if final and i.startswith('Mix') else r.get('registered_parent'))
             for i,r in lock['records'].items()}
    points={};eligible={}
    for n in lengths:
        for i in ids:
            for tier in TIERS:
                r=rs[i,int(n),tier]
                f=[speed(x) for x in r if x['finish']]
                score=v['metrics'][i][n][tier]
                same(score['completion_ci'],interval([int(x['finish']) for x in r],.05),'completion bounds')
                same(score['speed_ci'],interval(f,.05),'pace bounds')
                if tier=='ordinary':
                    points[i,n]=len(f)/len(r),float(np.mean(f)) if f else 0.
                    eligible[i,n]=len(f)>=20
    def dominates(i,j,n):
        a,b=points[i,n],points[j,n]
        return a!=b and a[0]>=b[0] and a[1]>=b[1]
    def frontier(group):
        return {n:sorted(i for i in group if eligible[i,n] and not any(
            eligible[j,n] and dominates(j,i,n) for j in group)) for n in lengths}
    old,new=frontier(refs),frontier(ids)
    check(v['prior' if final else 'previous'],old,'incumbents')
    check(v['frontier'],new,'observed frontier')

    pairs={};pvals={};family=set();controls=defaultdict(set)
    def calculate(i,j):
        if (i,j) not in pairs:
            pairs[i,j]={}
            for n in lengths:
                q,p=compare(rs,i,j,int(n))
                pairs[i,j][n]=q
                pvals[i,j,n]=p
            if len(pairs)%10==0:beat()
        return pairs[i,j]
    def compact(i,j):
        family.add((i,j))
        return {n:short(q) for n,q in calculate(i,j).items()}
    if final:
        refs.update(p for p in parents.values() if p)
        targets=ids
        methods={}
        for seed in c.SEEDS:
            actors={lock['records'][i]['arm']:i for i in lock['methods'] if lock['records'][i]['seed']==seed}
            for arm,i in actors.items():
                if arm!='B':methods[f'{arm}-B-{seed}']=calculate(i,actors['B'])
        same(v['paired_training_seeds'],methods,'Final seed comparisons')
        # Training contrasts carry no multiplicity fields and may overlap the claim family.
        pairs.clear();pvals.clear()
    else:
        check(set(v['groups']),set(lock['methods']),'method membership')
        for name,group in lock['methods'].items():
            block=[]
            for r in group:
                a,b,p=r['treatment'],r['control'],r['parent']
                controls[a].add(b)
                block.append(dict(r,vs_control=compact(a,b),vs_parent=compact(a,p),control_vs_parent=compact(b,p)))
            averages={n:{} for n in lengths}
            for n,k in product(lengths,('finish','paired_speed','hard','hard_speed')):
                values=[r['vs_control'][n][k] for r in block]
                averages[n][k]=dict(values=values,contributors=3-values.count(None),
                                    mean=None if None in values else fsum(values)/3.)
            same(v['groups'][name],dict(paired_seeds=block,seed_means=averages),'method '+name)
        for kind,field in [('nominees','registered_deployments'),('deployment','deployments')]:
            contrasts={}
            for key,i in lock[kind].items():
                p,w=key.split('-')
                if w=='64':continue
                j=lock[kind][p+'-64']
                contrasts[key]=dict(candidate=i,best64=j,contrast=compact(i,j) if i and j else None)
            same(v[field],contrasts,field)
        family.update(lock['endpoints'].items())
        targets=set(controls)|set(lock['endpoints'])
        if lock['endpoints']:targets|=ids-refs
    family.update((i,j) for i in targets for j in refs if j!=i)
    for i,j in sorted(family):calculate(i,j)
    # Holm step-down correction across the entire prespecified family.
    raw={(i,j,n,k):p for (i,j,n),tests in pvals.items() for k,p in tests.items()}
    adjusted={};running=0.
    for rank,k in enumerate(sorted(raw,key=raw.get)):
        running=min(1.,max(running,(len(raw)-rank)*raw[k]))
        adjusted[k]=running
    for (i,j),group in pairs.items():
        for n,q in group.items():q['holm']={k:adjusted[i,j,n,k] for k in ('speed','completion')}
    claimed=set()
    for i in targets:
        parent=parents[i]
        if not final and 'base_id' not in lock['records'][i]:continue
        claimed.add(i)
        ok=i in lock['allowed']
        if final:
            wins={j for a,j in family if a==i and all(q['practical'] and min(q['holm'].values())<.05
                                                     for q in pairs[i,j].values())}
        else:
            wins={j for a,j in family if a==i and all(supported(q,q['holm']) for q in pairs[i,j].values())}
        champion=all(i in new[n] for n in lengths) and (final or (refs-{i})<=wins)
        if champion:
            for j in sorted(ids-{i}):
                for n,q in calculate(i,j).items():
                    adj={k:min(1.,p*4*len(ids)*(len(ids)-1)) for k,p in pvals[i,j,n].items()}
                    q['champion_adjusted']=min(adj.values()) if final else adj
                    champion &= (q['practical'] and min(adj.values())<.05) if final else supported(q,adj)
        claim=dict(parent=parent,eligible=ok)
        if not ok:claim['descriptive_only']=True
        if final:
            claim.update(parent_gain=all(q['practical'] for q in pairs[i,parent].values()) if ok and parent else None,
                         overall=bool(champion and ok),adjusted_wins=sorted(wins) if ok else [],
                         strict_dominance={n:sorted(j for j in old[n] if j!=i and ok and pairs[i,j][n]['strict'])
                                           for n in lengths},
                         observed_extension={n:i in new[n] and not any(
                            all(x>=y for x,y in zip(points[j,n],points[i,n])) for j in refs
                            if j in lock['historical'] and not j.startswith('Mix')) for n in lengths})
            actual=dict(v['claims'][i])
            actual['strict_dominance']={n:sorted(js) for n,js in actual['strict_dominance'].items()}
        else:
            front={}
            for n in lengths:
                displaced=[j for j in old[n] if dominates(i,j,n)]
                front[n]=dict(displaced=displaced,observed_extension=i in new[n] and all(
                    points[i,n]!=points[j,n] for j in old[n]),strict_supported=[j for j in displaced
                    if ok and pairs[i,j][n]['strict'] and supported(pairs[i,j][n],pairs[i,j][n]['holm'])])
            claim.update(frontier=front,champion=bool(champion and ok),parent_gain=(parent in wins) if ok else None,
                         beats_control=sorted(controls[i]&wins) if ok else [],supported_wins=sorted(wins) if ok else [])
            actual=v['claims'][i]
        same(actual,claim,'claims '+i)
    check(set(v['claims']),claimed,'claim family')
    check({(i,j) for i in v['pairs'] for j in v['pairs'][i]},set(pairs),'pair family')
    for (i,j),q in pairs.items():same(v['pairs'][i][j],q,'pair '+i+' vs '+j)
    if final:
        nominee=lock['qualified_primary']
        check(v['deployed'],nominee,'validation nominee')
        check(v['reference'],'Living','registered incumbent')
        same(v['principal'],pairs[lock['primary'],'Living'],'registered principal')
        same(v['qualified_principal'],pairs[nominee,'Living'] if nominee!='Living' else None,'nominee')
