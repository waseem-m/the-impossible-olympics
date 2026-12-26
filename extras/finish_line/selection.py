"""Selection can only read development and validation. Test outcomes never route work."""
from collections import defaultdict
import math
import numpy as np
from fixed_race.report import metric
from .data import CORE,REPAIR,TIERS,rows,receipt,SEEDS

REFS=(*CORE,*REPAIR,'Mix1','Mix2','Mix3')
HIST=('Living','Fast','Living2','Geometry','Wide','Spring','Grad','Noise')


def split(xs,t):
    return [r for r in xs if r['tier']==t]


def match(a,b):
    assert len(a)==len(b)>0
    for u,v in zip(a,b):
        assert all(u[k]==v[k] for k in ('key','tier','layout','physics','start','distance'))


def delta(a,b):
    match(a,b)
    dy=np.array([int(x['finish'])-int(y['finish']) for x,y in zip(a,b)])
    pair=[(x['distance']/x['time'],y['distance']/y['time'])
          for x,y in zip(a,b) if x['finish'] and y['finish']]
    ratio=sum(x for x,y in pair)/sum(y for x,y in pair)-1 if pair else None
    return dict(f=float(dy.mean()),se=float(dy.std(ddof=1)/math.sqrt(len(dy))),
                joint=len(pair),speed=ratio)


def stats(out,stage,names):
    assert stage in ('dev','validation')
    table={}
    for i in names:
        if all(receipt(out,stage,n,i).exists() for n in (1,2)):
            table[i]={}
            for n in (1,2):
                data=rows(out,stage,n,i)
                table[i][n]={t:metric(split(data,t)) for t in TIERS}
    return table


def point(row,t='ordinary'):
    return row[t]['rate'],row[t]['pace'] or 0.


def dominates(a,b):
    return a!=b and all(x>=y for x,y in zip(a,b))


def frontier(table,n):
    # One-finish speed outliers are still reported, never a speed nomination.
    eligible={i:point(q[n]) for i,q in table.items() if q[n]['ordinary']['finishes']>=20}
    return {i for i,p in eligible.items() if not any(dominates(q,p) for q in eligible.values())}


def family(r):
    return r['view'] or (r.get('parent') or {}).get('name') or r['group']


def roles(table,n):
    if not table:
        return set()
    choices=set()
    for tier in ('ordinary','hard'):
        choices.add(max(sorted(table),key=lambda i:point(table[i][n],tier)))
    fast=[i for i in sorted(table) if table[i][n]['ordinary']['finishes']>=20]
    if fast:
        choices.add(max(fast,key=lambda i:point(table[i][n])[::-1]))
    return choices


def nominees(out,records,table):
    selected=set(REFS)&table.keys()
    groups=defaultdict(dict)
    careers=defaultdict(list)
    for i,m in table.items():
        r=records[i]
        groups[family(r)][i]=m
        if r.get('career'):
            careers[r['career']].append(i)
    for n in (1,2):
        selected.update(frontier(table,n))
        for group in groups.values():
            selected.update(roles(group,n))
            for t in ('ordinary','hard'):
                best=max(sorted(group),key=lambda i:point(group[i][n],t))
                top=group[best][n][t]['rate']
                if top<.25:
                    continue
                base=split(rows(out,'dev',n,best),t)
                for i in group:
                    gap=top-group[i][n][t]['rate']
                    if gap<=1/math.sqrt(len(base)-1):
                        change=delta(split(rows(out,'dev',n,i),t),base)
                        if gap<=change['se']+1e-10:
                            selected.add(i)
    first=set(selected)
    for ids in careers.values():
        ids.sort(key=lambda i:records[i]['age'])
        for j,i in enumerate(ids):
            if i in first:
                selected.update(ids[max(0,j-1):j+2])
    return sorted(selected)


def balance(m):
    # Lexicographic selection among qualified contenders. Never an official score.
    return (min(m[n]['hard']['rate'] for n in (1,2)),
            min(m[n]['ordinary']['rate'] for n in (1,2)),
            min(point(m[n])[1] for n in (1,2)))


def choose(table,ids,ref='Living'):
    ids=sorted(set(ids)&table.keys())
    if not ids:
        raise ValueError('no eligible contenders')
    def quality(i):
        m=table[i]
        safe=all(point(m[n])[0]>=point(table[ref][n])[0]-.05 and
                 point(m[n])[1]>=.97*point(table[ref][n])[1] and
                 m[n]['nominal']['rate']>=table[ref][n]['nominal']['rate']-.05 for n in (1,2))
        return safe,balance(m)
    return max(ids,key=quality)


def longitudinal(out,ids,parent):
    """Same seed block, contrasting each career against a frozen parent."""
    records=[]
    for i in ids:
        per=[]
        for n in (1,2):
            a,b=[rows(out,'dev',n,j) for j in (i,parent)]
            f=delta(split(a,'ordinary'),split(b,'ordinary'))
            hard=delta(split(a,'hard'),split(b,'hard'))
            rate=metric(split(a,'ordinary'))
            per.append(dict(**f,hard=hard['f'],rate=rate['rate'],pace=rate['pace'] or 0.))
        records.append(per)
    return records


def flags(block,earlier,front):
    gains=slow=flat=reversal=improving=credit=0
    for j,per in enumerate(block):
        speed=[u['speed'] for u in per if u['joint']>=20]
        if len(speed)==2:
            repair=max(u['hard'] for u in per)>=.05 and min(u['hard'] for u in per)>=-.05
            stayed=min(u['f'] for u in per)>=-.05
            gains+=int(repair and stayed and min(speed)>=-.03)
            slow+=int((repair or max(u['f'] for u in per)>=.05) and min(speed)<-.03)
            flat+=int(stayed and repair and max(speed)<.01)
        if len(earlier)>=2:
            series=[a[j] for a in earlier]+[per]
            def trends(k,n):
                return [p[n][k] for p in series]
            improving+=int(any(y[-1]>y[-2]>y[-3] for n in range(2)
                               for k in ('hard','rate','pace') for y in [trends(k,n)]))
            reversal+=int(any(max(y[:-1])>=.05 and max(y[:-1])-y[-1]>=.10
                              for n in range(2) for k in ('hard','f') for y in [trends(k,n)]))
        credit+=int(per[0]['f']>=-.05 and per[1]['f']<=-.15)
    return dict(advance=bool(gains or improving>=2 or front),reverse=bool(reversal),
                speed=bool(slow or flat>=2),slow=bool(slow),long_gap=credit>=2,
                improving=improving,gains=gains,front=bool(front))


def shortlist(out,records,table,methods):
    # Baselines and specialist role holders are locked even if selected by different criteria.
    archive={i:v for i,v in table.items() if 'experiment' not in records[i]}
    chosen=set((*CORE,'Mix1','Mix2','Mix3'))&table.keys()
    for group in [archive,table]:
        for n in (1,2):
            chosen.update(roles(group,n))
            chosen.update(frontier(group,n))
    for prefix in ('academy','clinic:'):
        pool=[i for i in archive if records[i]['view'].startswith(prefix)]
        if pool:
            chosen.add(choose(archive,pool))
    historical=sorted(chosen&archive.keys())
    children=sorted(table.keys()-archive.keys())
    primary=choose(table,children+['Mix1','Mix2','Mix3'] if children else set(table)-{'Living'})
    chosen.add(primary)
    if children:
        for n in (1,2):
            chosen.update(roles({i:table[i] for i in children},n))
    chosen.update(methods)
    for i in list(chosen):
        if 'experiment' in records[i]:
            chosen.add(records[i]['base_id'])
    return dict(names=sorted(chosen),primary=primary,historical=historical,methods=sorted(methods))
