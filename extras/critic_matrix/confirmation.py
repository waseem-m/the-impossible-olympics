"""One selection on validation. Re-score every competitor on unseen shared scenarios."""
from itertools import product

from critic_study import core, route, confirm
from critic_depth.confirmation import contrast
from finish_line import data, selection, pool
from tier1.common import read, save, sha, stamp
from .design import (GRID, ALL, WIDTHS, LABEL, II, HALF, END, PRIMARY, NEW,
                     depth, record, cases, verify_panel, verify_age)

PAIRS = ((256,128),(256,64),(128,64))


def select(out):
    ids=[LABEL(r,a) for r,a in product(ALL,GRID)]
    table=selection.stats(out,'validation',ids+list(core.BLOCKS))
    assert set(table)==set(ids)|set(core.BLOCKS)
    chosen={}
    nominees={}
    methods={}
    for p,w,s in ALL:
        choices=[LABEL((p,w,s),a) for a in GRID]
        chosen[f'{p}-{w}-{s}']=max(choices,key=lambda i:route.quality(out,table,p,i))
    for p in core.BLOCKS:
        for w in WIDTHS:
            opts=[chosen[f'{p}-{w}-{s}'] for s in core.SEEDS]
            nominees[f'{p}-{w}']=max(opts,key=lambda i:route.quality(out,table,p,i))
        for w,ref in PAIRS:
            for mode,age in [('start',HALF),('fixed',END),('selected',None)]:
                def name(width,seed):
                    return LABEL((p,width,seed),age) if age else chosen[f'{p}-{width}-{seed}']
                methods[f'{p}-{w}-v{ref}-{mode}']=[
                    dict(seed=s,parent=p,treatment=name(w,s),control=name(ref,s)) for s in core.SEEDS]
    return dict(selected=chosen,nominees=nominees,methods=methods)


def lock(out):
    seal_path=out/'confirmation-lock.json'
    keys={t:[q['key'] for q in cases(t,1)] for t in core.STAGES}
    if seal_path.exists():
        seal=read(seal_path)
        for tag in ('protocol','selection','extension'):
            assert seal[tag]==sha(out/f'{tag}.json')
        assert seal['keys']==keys
        assert seal['identities']=={i:data.identity(r) for i,r in seal['records'].items()}
        return seal
    if any((out/'races').glob('fresh*')):
        raise RuntimeError('Orphan confirmation data. Never repeat selection.')
    for age in GRID:
        pool.tick()
        assert read(out/'rungs'/f'{age}.json')==verify_age(out,age,ALL)
    nominations=select(out)
    data.freeze(out/'selection.json',nominations)
    manifest=II/'confirmation-lock.json'
    assert sha(manifest)==read(out/'extension.json')['roster']
    prior=read(manifest)
    records=dict(prior['records'])
    refs=sorted(records)
    assert sha(II/'selection.json')==prior['selection']
    choices=read(II/'selection.json')['selected']
    assert depth.MIX_B in refs and all(nominations['selected'][k]==v for k,v in choices.items())
    endpoints={}
    for r in ALL:
        p,w,s=r
        endpoints[LABEL(r,END)]=LABEL(r,HALF)
        for i in [LABEL(r,HALF),LABEL(r,END),nominations['selected'][f'{p}-{w}-{s}']]:
            entry=record(out,r,int(i.rsplit('-',1)[1]))
            if i in records:
                assert data.identity(records[i])==data.identity(entry)
            else:
                assert r in NEW
            records[i]=entry
    identities={i:data.identity(r) for i,r in records.items()}
    assert len(records)==len(set(identities.values()))
    seal=dict(at=stamp(),records=records,identities=identities,references=refs,keys=keys,
              **nominations,endpoints=endpoints,primary=PRIMARY[0],co_primary=list(PRIMARY),
              **{t:sha(out/f'{t}.json') for t in ('protocol','extension','selection')})
    save(seal_path,seal)
    return seal


def fresh(out,stage,n,i,r):
    core.evaluate(out,stage,n,i,r,panel=cases)


def interactions(out):
    if (out/'interactions.json').exists():
        return
    results={}
    for p,(w,ref),s,n in product(core.BLOCKS,PAIRS,core.SEEDS,(1,2)):
        pool.tick()
        ids=[LABEL((p,v,s),a) for v in (w,ref) for a in (END,HALF)]
        xs=[[x for t in core.STAGES for x in data.rows(out,t,n,i)] for i in ids]
        for tier in data.TIERS:
            results[f'{p}-{w}-{ref}-{s}-{n}-{tier}']=dict(parent=p,width=w,reference=ref,
                    seed=s,distance=n*24,tier=tier,**contrast(*(selection.split(x,tier) for x in xs)))
    save(out/'interactions.json',results)


def assess(out,seal):
    confirm.assess(out,seal,verify=verify_panel)
    interactions(out)
