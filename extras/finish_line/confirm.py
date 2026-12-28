"""Single use confirmation. Paired inference is always within distance and tier."""
from collections import defaultdict
from itertools import chain
import numpy as np
from scipy.stats import binomtest,ttest_1samp
from tier1.common import save, read, sha, stamp
from fixed_race.report import metric, ci, paired
from .data import TIERS, SEEDS, receipt, rows, identity, freeze, panel
from .selection import match, split, point, dominates, frontier

STAGES=('test0','test1','test2')


def comparison(a,b):
    match(a,b)
    result={}
    for t in TIERS:
        x,y=split(a,t),split(b,t)
        p=paired(x,y)
        joint=[(u['distance']/u['time'],v['distance']/v['time'])
               for u,v in zip(x,y) if u['finish'] and v['finish']]
        p['relative_speed']=sum(z[0] for z in joint)/sum(z[1] for z in joint)-1 if joint else None
        result[t]=p
    q=result['ordinary']
    h=result['hard']
    result['hard_warning']=h['finish_change']<=-.10 or h['finish_ci'][1]<-.05
    result['retained']=result['nominal']['finish_change']>=-.05 and not result['hard_warning']
    result['practical']=bool(q['practical_pair'] and result['retained'])
    result['strict']=bool(q['strict_pair'] and result['retained'])
    return result


def pvalues(a,b):
    x,y=split(a,'ordinary'),split(b,'ordinary')
    wins=sum(int(u['finish'] and not v['finish']) for u,v in zip(x,y))
    losses=sum(int(v['finish'] and not u['finish']) for u,v in zip(x,y))
    gap=[u['distance']/u['time']-v['distance']/v['time']
         for u,v in zip(x,y) if u['finish'] and v['finish']]
    finish=binomtest(wins,wins+losses,alternative='greater').pvalue if wins+losses else 1.
    pace=float(ttest_1samp(gap,0.,alternative='greater').pvalue) if len(gap)>=20 and np.ptp(gap)>1e-12 else 1.
    return finish,pace


def holm(values):
    out={}
    worst=0.
    for j,k in enumerate(sorted(values,key=values.get)):
        worst=max(worst,min(1.,(len(values)-j)*values[k]))
        out[k]=worst
    return out


def parent_of(i,r):
    if 'base_id' in r:
        return r['base_id']
    if i.startswith('Mix'):
        return 'Living'
    return r.get('registered_parent')


def confirm(out,d,roster,shortlist):
    if (out/'verdict.json').exists():
        return
    ids=shortlist['names']
    seal=dict(**shortlist,identities={i:identity(roster[i]) for i in ids},
              keys={s:[q['key'] for q in panel(s,1)] for s in STAGES},
              reference='Living',protocol_sha=sha(out/'protocol.json'))
    freeze(out/'confirmation-lock.json',seal)
    if not d.batch('independent confirmation',chain.from_iterable(
            d.races(s,roster,ids) for s in STAGES)):
        raise RuntimeError('Confirmation incomplete. Withhold promotions.')
    paths=[receipt(out,s,n,i) for s in STAGES for n in (1,2) for i in ids]
    freeze(out/'confirmed-receipts.json',{str(p.relative_to(out)):sha(p) for p in paths})
    evidence={}
    table={}
    for i in ids:
        evidence[i]={}
        table[i]={}
        for n in (1,2):
            xs=[]
            for s in STAGES:
                packet=read(receipt(out,s,n,i))
                assert packet['identity']==seal['identities'][i]
                assert [(x['key'],x['tier']) for x in packet['rows']]==[
                    (q['key'],q['tier']) for q in panel(s,n)]
                xs.extend(packet['rows'])
            assert len({x['key'] for x in xs})==528
            evidence[i][n]=xs
            table[i][n]={t:dict(metric(split(xs,t)),
                     completion_ci=ci([int(x['finish']) for x in split(xs,t)]),
                     speed_ci=ci([x['distance']/x['time'] for x in split(xs,t) if x['finish']]))
                     for t in TIERS}
    assess(out,roster,seal,table,evidence)


def assess(out,roster,seal,table,evidence):
    ids=seal['names']
    primary=seal['primary']
    # Frontier is the pre-campaign eligible athlete set including recovered contenders.
    old={k:table[k] for k in seal['historical'] if not k.startswith('Mix')}
    refs=set(old)
    for i in ids:
        parent=parent_of(i,roster[i])
        if parent:
            refs.add(parent)
    assert refs.issubset(ids)
    both={}
    unadjusted={}
    for i in ids:
        both[i]={}
        for j in sorted(refs-{i}):
            a,b=evidence[i],evidence[j]
            cmp={n:comparison(a[n],b[n]) for n in (1,2)}
            both[i][j]=cmp
            for n in (1,2):
                for ep,p in zip(('completion','speed'),pvalues(a[n],b[n])):
                    unadjusted[i,j,n,ep]=p
    adjusted=holm(unadjusted)
    old_front={n:frontier(old,n) for n in (1,2)}
    new_front={n:frontier(table,n) for n in (1,2)}
    claims={}
    for i in ids:
        parent=parent_of(i,roster[i])
        wins=[]
        for j,by_length in both[i].items():
            for n,p in by_length.items():
                p['holm']={e:adjusted[i,j,n,e] for e in ('completion','speed')}
            if all(p['practical'] and min(p['holm'].values())<.05 for p in by_length.values()):
                wins.append(j)
        def improves(j):
            return all(both[i][j][n]['practical'] for n in (1,2))
        extends={n:i in new_front[n] and not any(
            all(a>=b for a,b in zip(point(v[n]),point(table[i][n]))) for v in old.values())
                 for n in (1,2)}
        claims[i]=dict(parent=parent,parent_gain=improves(parent) if parent else None,
                       observed_extension=extends,adjusted_wins=wins,
                       strict_dominance={n:[j for j in old_front[n] if i!=j and
                            both[i][j][n]['strict']] for n in (1,2)},
                       overall=False)
    # Compare a potential champion with ALL other sealed athletes, including new finalists.
    # Additional multiplicity adjustment covers all pairwise comparisons in this family.
    for i in ids:
        if not all(i in new_front[n] for n in (1,2)):
            continue
        champion=True
        for j in ids:
            if i==j:
                continue
            for n in (1,2):
                p=both[i].get(j,{}).get(n)
                if p is None:
                    p=comparison(evidence[i][n],evidence[j][n])
                    both[i].setdefault(j,{})[n]=p
                ps=pvalues(evidence[i][n],evidence[j][n])
                p['champion_adjusted']=min(1.,min(ps)*4*len(ids)*(len(ids)-1))
                if not p['practical'] or p['champion_adjusted']>=.05:
                    champion=False
        claims[i]['overall']=champion
    by_seed=defaultdict(dict)
    for i in seal['methods']:
        r=roster[i]
        by_seed[r['seed']][r['arm']]=i
    method={}
    for s,group in by_seed.items():
        for arm,i in group.items():
            if arm=='B':
                continue
            j=group['B']
            method[f'{arm}-B-{s}']={n:comparison(evidence[i][n],evidence[j][n]) for n in (1,2)}
    from correction.qualification import authorize
    authorize(claims,seal)
    nominee=seal.get('qualified_primary',primary)
    save(out/'verdict.json',dict(at=stamp(),primary=primary,reference='Living',
         deployed=nominee,qualified_principal=both[nominee]['Living'] if nominee!='Living' else None,
         principal=both[primary]['Living'],metrics=table,claims=claims,pairs=both,
         paired_training_seeds=method,prior={n:sorted(v) for n,v in old_front.items()},
         frontier={n:sorted(v) for n,v in new_front.items()}))
