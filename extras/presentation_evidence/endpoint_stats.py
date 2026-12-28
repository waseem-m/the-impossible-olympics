"""Validation-only analysis. The independent sampling unit here is a scenario key."""
from functools import lru_cache
from math import isclose, isfinite
from statistics import fmean, stdev

import numpy as np

from .endpoint import CONFIGS as ORDER
from .endpoint_data import AGE as BUDGET, FIRST, SEEDS
from .safety import require

SPLITS = {"nominal": 32, "ordinary": 96, "hard": 48}
PAIRS = ("B-A", "C-B", "C-A")
MINIMUM = 20
ALL = "equal seed mean"
SCOPE = ("Supplementary matched evaluation · Final Robustness · original validation · "
         "12,582,912 decisions")
CONFIGS = tuple(f"{name}-gae0.995-kl0" for name in ORDER)


@lru_cache(maxsize=3)
def design(n):
    """Draw once per tier. Use multiplicities on full scenarios, never re-draw on finishers."""
    indices = np.random.default_rng(648).integers(n, size=(2000, n))
    weights = np.ones((2001, n))
    for i, row in enumerate(indices, 1):
        weights[i] = np.bincount(row, minlength=n)
    weights.flags.writeable = False
    return weights


def _estimate(record, name, series):
    # Element 0 is the observation. A draw without joint support invalidates
    # the interval only. Never drop a draw or replace a missing pace by zero.
    point = lo = hi = None
    if series is not None:
        point = float(series[0])
        require(isfinite(point), "Undefined point estimate")
        if np.isfinite(series[1:]).all():
            lo, hi = map(float, np.percentile(series[1:], [1.25,98.75]))
    record.update({name:point, name+"_lo":lo, name+"_hi":hi})


def _means(weights, values, masks):
    denom = masks.astype(float) @ weights.T
    total = np.where(masks, values, 0.) @ weights.T
    means = np.divide(total, denom, out=np.full_like(total, np.nan), where=denom>0)
    # The fourth estimate always weights all three training seeds equally.
    return np.vstack([means, means.mean(axis=0)])


def _support(mask, j):
    counts = mask.sum(axis=1)
    return int(counts[j] if j<3 else counts.min())


def _speed(row, before, after, support):
    row.update(min_joint=support, supported=support>=MINIMUM)
    ok = row["supported"]
    row["earlier_mps"] = float(before[0]) if ok else None
    row["later_mps"] = float(after[0]) if ok else None
    _estimate(row, "delta_mps", after-before if ok else None)
    _estimate(row, "change_pct", (after/before-1)*100 if ok else None)


def cell(times, distance):
    """Return condition, pairwise and common-subset rows for one config, length and tier.

    Shape is seed × condition × matched key. NaN means no legal finish.
    """
    t = np.asarray(times, dtype=float)
    require(t.ndim==3 and t.shape[:2]==(3,3) and t.shape[-1] in SPLITS.values(), "Panel shape")
    require(np.all(np.isnan(t) | ((t>0) & (t<=distance/2))), "Illegal time")
    weights = design(t.shape[-1])
    done = np.isfinite(t)
    speed = distance/t
    abc = done.all(axis=1)
    common = [_means(weights, x, abc) for x in speed.transpose(1,0,2)]
    rates, conditions, pairs, triples = [], [], [], []
    for i, name in enumerate("ABC"):
        ok = done[:,i]
        rate = _means(weights, ok, np.ones_like(ok))
        pace = _means(weights, speed[:,i], ok)
        rates.append(rate)
        for j, seed in enumerate((*SEEDS, ALL)):
            mask = ok[j] if j<3 else ok
            support = _support(ok,j)
            row = dict(seed=seed, condition=name, attempts=mask.size, finishes=int(mask.sum()),
                       min_finishes=support, seed_sd_pp=stdev(rate[:3,0]*100) if j==3 else None)
            _estimate(row, "completion_pct", rate[j]*100)
            _estimate(row, "finisher_mps", pace[j] if support>=MINIMUM else None)
            conditions.append(row)
    for name, (x,y) in zip(PAIRS, [(0,1),(1,2),(0,2)], strict=True):
        joint = done[:,x] & done[:,y]
        earlier, later = [_means(weights, speed[:,i], joint) for i in (x,y)]
        dt = _means(weights, t[:,y]-t[:,x], joint)
        diff = 100*(rates[y]-rates[x])
        for j, seed in enumerate((*SEEDS, ALL)):
            selected = j if j<3 else slice(None)
            a,b = done[selected,x],done[selected,y]
            scope = dict(seed=seed, contrast=name)
            row = dict(scope, attempts=a.size, gained=int((~a & b).sum()), lost=int((a & ~b).sum()),
                       neither=int((~a & ~b).sum()), joint=int((a & b).sum()),
                       seed_sd_pp=stdev(diff[:3,0]) if j==3 else None)
            _estimate(row,"change_pp",diff[j])
            _speed(row,earlier[j],later[j],_support(joint,j))
            _estimate(row,"delta_seconds",dt[j] if row["supported"] else None)
            delta = (t[selected,y]-t[selected,x])[joint[selected]]
            for field, result in (("faster",delta<0),("slower",delta>0),("tied",delta==0)):
                row[field] = int(result.sum()) if row["supported"] else None
            pairs.append(row)
            triple = dict(scope, joint=int(abc[selected].sum()))
            _speed(triple,common[x][j],common[y][j],_support(abc,j))
            triples.append(triple)
    return conditions, pairs, triples


def _same(x,y):
    require(isclose(x,y,rel_tol=1e-10,abs_tol=1e-10), "Endpoint arithmetic disagreement")


def verify(raw, distance, tables):
    """Recount observed results directly from row times, without weighted arrays."""
    conditions, pairs, common = tables
    require(all(len(rows)==12 for rows in tables),"Incomplete table")
    for j,seed in enumerate((*SEEDS,ALL)):
        blocks = raw[j:j+1] if j<3 else raw
        def recount(indices):
            return [[p for p in zip(*block,strict=True) if all(p[i] is not None for i in indices)]
                    for block in blocks]

        for i,name in enumerate("ABC"):
            row = conditions[4*i+j]
            finishes = recount([i])
            n = sum(len(s) for s in finishes)
            require((seed,name,n)==(row['seed'],row['condition'],row['finishes']),"Condition counts")
            _same(100*n/row['attempts'],row['completion_pct'])
            if min(map(len,finishes))>=MINIMUM:
                _same(fmean(fmean(distance/v[i] for v in s) for s in finishes),row['finisher_mps'])
            else:
                require(row['finisher_mps'] is None,"Unsupported descriptive speed")
        for table, shared in ((pairs,False),(common,True)):
            for k,label in enumerate(PAIRS):
                y,x = ("ABC".index(s) for s in label.split("-"))
                r = table[k*4+j]
                both = recount(range(3) if shared else [x,y])
                minimum=min(map(len,both))
                require((r["seed"],r["contrast"],r["joint"],r["min_joint"],r["supported"])==
                        (seed,label,sum(map(len,both)),minimum,minimum>=MINIMUM),"Wrong support")
                if not shared:
                    require(r['gained']==conditions[4*y+j]['finishes']-r['joint'] and
                            r['lost']==conditions[4*x+j]['finishes']-r['joint'] and
                            sum(r[f] for f in ('gained','lost','neither','joint'))==r['attempts'],
                            "Transition counts")
                    _same(r['change_pp'],100*(r['gained']-r['lost'])/r['attempts'])
                if minimum<MINIMUM:
                    require(all(v is None for field,v in r.items() if
                                field.startswith(('change_pct','delta_','earlier_','later_')) or
                                field in ('faster','slower','tied')), "Insufficient support")
                    continue
                a,b = [fmean(fmean(distance/v[i] for v in s) for s in both) for i in (x,y)]
                for got, expected in ((r['earlier_mps'],a),(r['later_mps'],b),
                                      (r['delta_mps'],b-a),(r['change_pct'],100*(b/a-1))):
                    _same(got,expected)
                if not shared:
                    _same(r['delta_seconds'],fmean(fmean(v[y]-v[x] for v in s) for s in both))
                    require(r['joint']==r['faster']+r['slower']+r['tied'],"Joint outcomes")
        a,b,c = pairs[j::4]
        _same(a["change_pp"]+b["change_pp"],c["change_pp"])
        a,b,c = common[j::4]
        if c["supported"]:
            _same(a["delta_mps"]+b["delta_mps"],c["delta_mps"])
            _same((1+a["change_pct"]/100)*(1+b["change_pct"]/100),1+c["change_pct"]/100)


def analyse(spec, cases, check):
    groups, scenarios = {}, {}
    conditions,pairs,common = [],[],[]
    require(set(cases)<=set(spec['participants']) and cases, "Unregistered endpoints")
    if "groups" in spec:
        require(any(set(cases)==set(sum(spec["groups"][:i],[])) for i in range(1,len(spec["groups"])+1)),
                "Partial diagnostic group")
    for key, arms in cases.items():
        entry = spec['participants'][key]
        config,seed = entry['config'],int(entry['seed'])
        require(config in CONFIGS and seed in SEEDS and key==f"{config}-{seed}-{BUDGET}"
                and set(arms)==set('ABC'),"Inconsistent endpoint")
        groups.setdefault(config,{})[seed]=arms
        for panels in arms.values():
            require(set(panels)=={24,48},"Incomplete lengths")
            for distance,rows in panels.items():
                require(len(rows)==sum(SPLITS.values()),"Incomplete panel")
                tiers = [tier for tier,n in SPLITS.items() for _ in range(n)]
                for idx,row in enumerate(rows):
                    require((row['key'],row['distance'],row['tier'])==(FIRST+idx,distance,tiers[idx]),
                            "Invalid scenario order")
                    signature = [row[f] for f in ('physics','layout','start','dt','repeats')]
                    require(signature==scenarios.setdefault((distance,idx),signature),"Changed scenario")
                    require(type(row['finish']) is bool and row['finish']==(row['time'] is not None)
                            and (not row['finish'] or row['failure'] is None and
                                 row['prefix']==3*distance//24),"Illegal outcome")
        check()
    for config in CONFIGS:
        if config not in groups:
            continue
        group = groups[config]
        require(set(group)==set(SEEDS),"Incomplete seed block")
        for distance in (24,48):
            for tier in SPLITS:
                check()
                raw = [[[r['time'] for r in group[s][arm][distance] if r['tier']==tier]
                        for arm in 'ABC'] for s in SEEDS]
                tables = cell(raw,distance)
                verify(raw,distance,tables)
                for out, source in zip((conditions,pairs,common),tables,strict=True):
                    out.extend(dict(config=config,distance=distance,tier=tier,**row) for row in source)
    return conditions,pairs,common
