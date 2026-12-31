"""Phase A. Freeze eligibility before evaluating corrected inputs and spacing."""
from itertools import chain
import json
from pathlib import Path
import statistics
import numpy as np
from tier1.common import save,read,stamp,sha,versions
from .data import (root, inventory, revision, interpolate, reusable, receipt, rows,
                   CORE, DIA, REPAIR, SEEDS, PANEL, DIAG, VERSION, panel, FX, HP)
from .pool import Dispatch


def gaps(out,i,b,n):
    return [z for j in range(24) for z in rows(out,f'gap{b}-{j}',n,i)]


def effects(out,blocks):
    """One independent observation per start. Positive effects mean additional Fast losses."""
    report={}
    for i in DIA:
        short=[z for b in range(blocks) for z in gaps(out,i,b,1)]
        long=[z for b in range(blocks) for z in gaps(out,i,b,2)]
        def index(items):
            return {(x['key'],tuple(x['offsets'])):int(x['finish']) for x in items}
        a,c=index(short),index(long)
        keys=sorted({z[0] for z in a})
        report[i]=np.array([[a[k,(0,)]-a[k,(s,)] for s in (-1.25,1.25)]+
                            [a[k,(0,)]-c[k,(0,0)]] for k in keys])
    def compare(i):
        d=report[i]-report['Living']
        draws=np.random.default_rng(3902).integers(len(d),size=(4000,len(d)))
        avg=d.mean(0)
        return dict(delta=avg.tolist(),interval=np.quantile(d[draws].mean(1),[.025,.975],axis=0).tolist())
    results={i:compare(i) for i in DIA}
    left,right,late=results['Fast']['delta']
    # A single order must also show a positive cluster-bootstrap lower bound.
    spacing=(min(left,right)>0 and (left+right)/2>=.15) or any(
        v>=.15 and lo>0 for v,lo in zip((left,right),results['Fast']['interval'][0][:2]))
    length=late>=.15
    arms=['A','B','C'] if length and spacing else ['B','C'] if spacing else ['A','B'] if length else []
    # Inconclusive after both blocks: first resolve duration without enriching gaps.
    if not arms and blocks==2:
        arms=['A','B']
    return dict(blocks=blocks,effects=results,spacing=spacing,length=length,arms=arms,
                fallback=not spacing and not length and blocks==2)


def smoke(out):
    expected={'Ramp':[14,1],'Original':[21,0],'Preview':[15,9],'Full':[16,8],'Living':[19,16]}
    counts={}
    for i in expected:
        counts[i]=[]
        for n in (1,2):
            data=rows(out,'dev',n,i)
            sub=[z for t,m in zip(('nominal','ordinary','hard'),(4,12,8))
                 for z in [v for v in data if v['tier']==t][:m]]
            counts[i].append(sum(int(z['finish']) for z in sub))
    assert counts.keys()==expected.keys() and all(len(v)==2 and all(0<=n<=24 for n in v) for v in counts.values())
    return counts


def start():
    out=root()
    if (out/'screen-done.json').exists():
        return
    if not (out/'observation-check.json').exists():
        from .parity import check
        check(out)
    file=out/'screen.json'
    if not file.exists():
        r,aliases=inventory()
        interpolate(out/'mix',r)
        save(file,dict(at=stamp(),revision=revision(),versions=versions(),adapter=VERSION,
                       keys=dict(test=PANEL,diagnostic=DIAG,seeds=SEEDS),
                       source=sha(FX/'fixed-distance-v2/registration.json'),
                       aliases=aliases,records=r))
    r=read(file)['records']
    cache=reusable()
    first=CORE+REPAIR+('Mix1','Mix2','Mix3')
    with Dispatch(out) as d:
        if not d.batch('anchors',d.races('dev',r,first,cache)):
            raise RuntimeError('Incomplete mandatory reference bank')
        if not (out/'examples.json').exists():
            save(out/'examples.json',smoke(out))
        for b in (0,1):
            work=chain.from_iterable(d.races(f'gap{b}-{j}',r,DIA) for j in range(24))
            if not d.batch(f'spacing-{b}',work):
                raise RuntimeError('Incomplete spacing block')
            route=effects(out,b+1)
            if route['arms']:
                break
        if not (out/'route.json').exists():
            save(out/'route.json',route)
        d.batch('matched validation',d.races('validation',r,first,cache))
        # Avoid filtering the screen using any prior selection. Earlier rungs remain eligible.
        ordered=sorted(r,key=lambda i:(r[i].get('kl') not in (.176777,.210224,1.,2.),
                                       not r[i]['view'].startswith(('academy','clinic:')),
                                       r[i]['name']))
        d.batch('recovered inventory',d.races('dev',r,ordered,cache))
    missing=[i for i in r if not all(receipt(out,'dev',n,i).exists() for n in (1,2))]
    save(out/'screen-done.json',dict(at=stamp(),missing=missing,records=len(r)))


if __name__=='__main__':
    start()
