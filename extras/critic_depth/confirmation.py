"""One-way validation selection, fresh locked comparisons and width-by-time interactions."""
from statistics import mean

from critic_study import core, confirm, route
from finish_line import data, selection
from finish_line.pool import tick
from fixed_race.report import ci
from tier1.common import read, save, sha, stamp
from .design import START, END, GRID, RUNS, PRIOR, MIX_B, cases, label
from .training import record


def select(out):
    # Only validation is visible here. The fixed endpoint always advances.
    ids=[label(run,a) for run in RUNS for a in GRID]
    table=selection.stats(out,'validation',ids+list(core.BLOCKS))
    assert len(table)==len(ids)+len(core.BLOCKS)
    chosen={}
    for p,w,s in RUNS:
        options=[label((p,w,s),a) for a in GRID]
        chosen[f'{p}-{w}-{s}']=max(options,key=lambda i:route.quality(out,table,p,i))
    winners={}
    groups={}
    for p,(_,widths) in core.BLOCKS.items():
        for w in (64,*widths):
            seq=[chosen[f'{p}-{w}-{s}'] for s in core.SEEDS]
            winners[f'{p}-{w}']=max(seq,key=lambda i:route.quality(out,table,p,i))
        for w in widths:
            for mode,age in [('start',START),('fixed',END),('selected',None)]:
                rows=[]
                for s in core.SEEDS:
                    t,c=[label((p,v,s),age) if age else chosen[f'{p}-{v}-{s}'] for v in (w,64)]
                    rows.append(dict(seed=s,parent=p,treatment=t,control=c))
                groups[f'{p}-{w}-{mode}']=rows
    return dict(selected=chosen,nominees=winners,methods=groups)


def lock(out):
    receipt=out/'confirmation-lock.json'
    if receipt.exists():
        seal=read(receipt)
        for tag in ('protocol','selection','extension'):
            assert seal[tag]==sha(out/f'{tag}.json')
        assert seal['keys']=={t:[q['key'] for q in cases(t,1)] for t in core.STAGES}
        return seal
    if any((out/'races').glob('fresh*')):
        raise RuntimeError('Cannot reselect with orphan fresh evidence')
    for age in GRID:
        for rel,sig in read(out/'rungs'/f'{age}.json').items():
            assert sha(out/rel)==sig,rel
        tick()
    nominations=select(out)
    data.freeze(out/'selection.json',nominations)
    archive=read(PRIOR/'confirmation-lock.json')
    assert sha(PRIOR/'confirmation-lock.json')==read(out/'protocol.json')['prior']['confirmation-lock']
    records=dict(archive['records'])
    refs=sorted(records)
    assert MIX_B in refs
    endpoints={}
    for run in RUNS:
        p,w,s=run
        original=label(run,START)
        assert original in refs
        endpoints[label(run,END)]=original
        best=nominations['selected'][f'{p}-{w}-{s}']
        for age in {START,END,int(best.rsplit('-',1)[-1])}:
            i=label(run,age)
            rec=record(out,run,age)
            if i in records:
                assert data.identity(records[i])==data.identity(rec)
            else:
                records[i]=rec
    identities={i:data.identity(r) for i,r in records.items()}
    assert len(set(identities.values()))==len(records)
    seal=dict(at=stamp(),references=refs,records=records,identities=identities,
              methods=nominations['methods'],nominees=nominations['nominees'],endpoints=endpoints,
              primary='width-by-duration',mix_b=MIX_B,
              keys={t:[q['key'] for q in cases(t,1)] for t in core.STAGES},
              **{k:sha(out/f'{k}.json') for k in ('protocol','selection','extension')})
    save(receipt,seal)
    return seal


def fresh(out,t,n,i,r):
    core.evaluate(out,t,n,i,r,panel=cases)


def verify(out,t,n,i,r):
    return core.verify_rows(out,t,n,i,r,panel=cases)


def contrast(new, old, base_new, base_old):
    """Common four-way finisher subset avoids comparing different pace denominators."""
    for other in (old,base_new,base_old):
        selection.match(new,other)
    comp,pace=[],[]
    for group in zip(new,old,base_new,base_old,strict=True):
        a,b,c,d=[int(r['finish']) for r in group]
        comp.append((a-b)-(c-d))
        if all((a,b,c,d)):
            x,y,u,v=[r['distance']/r['time'] for r in group]
            pace.append((x-y)-(u-v))
    return dict(races=len(comp),completion=mean(comp),completion_ci=ci(comp,.025),
                joint=len(pace),speed=mean(pace) if len(pace)>=20 else None,
                speed_ci=ci(pace,.025) if len(pace)>=20 else None)


def assess(out,seal):
    confirm.assess(out,seal,verify=verify)
    if (out/'interactions.json').is_file():
        return
    results={}
    for p,(_,widths) in core.BLOCKS.items():
        for w in widths:
            for s in core.SEEDS:
                ids=[label((p,v,s),a) for v in (w,64) for a in (END,START)]
                for n in (1,2):
                    tick()
                    xs=[[x for t in core.STAGES for x in data.rows(out,t,n,i)] for i in ids]
                    for tier in data.TIERS:
                        key=f'{p}-{w}-{s}-{24*n}-{tier}'
                        results[key]=dict(parent=p,width=w,seed=s,distance=24*n,tier=tier,
                            **contrast(*(selection.split(x,tier) for x in xs)))
    save(out/'interactions.json',results)
