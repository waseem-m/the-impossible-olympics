"""Register first. Reuse only development, validation, probes and reference identities."""
from itertools import product
from pathlib import Path

from archive_store import artifacts, workspace
from critic_depth import design as depth
from critic_study import core
from finish_line import data, pool, practice
from fixed_race.lengths import SECOND_DRAW
from hpo.design import digest
from tier1.common import read, sha, versions, stamp, save

LOCAL = workspace()/'rl-matrix-local'
II = workspace()/'rl-depth/extras/results/artifacts/critic-depth-v1'
GRID, HALF, END = depth.GRID, depth.START, depth.END
WIDTHS = 64,128,256
NEW = tuple(product(('Fast','Living2'), (256,), core.SEEDS))
ALL = tuple(product(core.BLOCKS, WIDTHS, core.SEEDS))
LABEL = depth.label
KEY = 2_130_000_000
PANELS = ('dev','validation')
COUNTS = dict(dev=(12,36,24), validation=(32,96,48))
PRIMARY = ('Fast-256-v128-fixed','Living2-256-v128-fixed')


def root():
    out = artifacts('critic-matrix-v1')
    if out.is_symlink():
        raise ValueError(out)
    out.mkdir(exist_ok=True)
    return out


def where(out,run,age):
    return depth.path(out,run) if run in NEW else depth.locate(II,*run,age)


def cases(t,n):
    if t in PANELS:
        return data.panel(t,n)
    return [dict(q,key=KEY+1000*core.STAGES.index(t)+j)
            for j,q in enumerate(data.panel('validation',n))]


def check_keys():
    depth.check_keys()
    other = {q['key'] for t in (*core.STAGES,*PANELS)
             for panel in (core.cases,depth.cases) for q in panel(t,1)}
    other.update(q['key'] for t in ('test0','test1','test2') for q in data.panel(t,1))
    other.update(range(core.PROBE,core.PROBE+16))
    keys = [q['key'] for t in core.STAGES for q in cases(t,1)]
    full = {k+d for k in keys for d in (0,SECOND_DRAW)}
    assert len(keys)==528 and len(full)==1056 and max(full)<2**31
    assert min(full)>1_940_000_000 and full.isdisjoint(k+d for k in other for d in (0,SECOND_DRAW))


def sources():
    here = Path(__file__).resolve().parent
    files = [*here.glob('*.py'),here/'README.md',here/'service.sh']
    for name in ('critic_study','critic_depth','finish_line'):
        files.extend((here.parent/name).glob('*.py'))
    files.extend(here.parent/p for p in ('fixed_race/worker_capacity.py','fixed_race/report.py'))
    return {str(f.relative_to(here.parent)):sha(f) for f in files if not f.name.startswith('test')}


def register(out):
    check_keys()
    assert len(ALL)==27 and set(ALL)==set(NEW).union(depth.RUNS) and len(NEW)==6
    old = read(II/'protocol.json')
    assert old['versions']==versions() and old['training']==core.sources()
    assert old['code']==depth.file_hashes() and old['grid']==list(GRID)
    jobs = {}
    for run in NEW:
        p,w,s=run
        base=core.spec(p,64,s)
        job=core.spec(*run)
        assert base==practice.spec(base['parent'],s,core.BLOCKS[p][0])
        assert sha(Path(base['parent']['weights']))==base['parent']['checksum']
        assert dict(job,cfg=dict(job['cfg'],critic=64))==base
        assert job['cfg']['critic']==256 and job['cfg']['actor']==64
        jobs[LABEL(run,END)]=dict(job=job,digest=digest(job),control=digest(base),
                                 actor=read(core.previous(p,s)/'init.json')['actor'])
    meta=dict(previous=sha(II/'protocol.json'),jobs=jobs,code=sources(),training=old['training'],
              versions=versions(),primary=list(PRIMARY),grid=list(GRID),seeds=list(core.SEEDS),
              decisions=len(NEW)*END,panels={t:cases(t,1) for t in (*PANELS,*core.STAGES)},
              offset=SECOND_DRAW,guards=old['guards'],workers=21,reserve_gib=20,
              training_stop=core.TRAIN_STOP,close=core.CLOSE,
              selection='15 validation ages, parent guard, worst-distance hard, ordinary, pace, earliest',
              exploratory=True)
    f=out/'protocol.json'
    if not f.exists():
        save(f,dict(meta,at=stamp(),revision=data.revision()))
    else:
        assert {k:v for k,v in read(f).items() if k not in ('at','revision')}==meta


def record(out,run,age):
    p,w,s=run
    dest=where(out,run,age)
    r=data.snapshot(dest/f'policy-{age}.json',f'{p}-w{w}-{s}')
    return dict(r,base_id=p,critic=w,arm=core.BLOCKS[p][0])


def verify_panel(out,stage,n,i,r):
    rows=core.verify_rows(out,stage,n,i,r,panel=cases)
    expected=COUNTS.get(stage,COUNTS['validation'])
    assert tuple(sum(x['tier']==t for x in rows) for t in data.TIERS)==expected
    assert len(set(x['key'] for x in rows))==len(rows)
    return rows


def verify_age(out,age,runs):
    sources={}
    for run in runs:
        dest=where(out,run,age)
        assert read(dest/'job.json')==core.spec(*run)
        assert read(dest/'init.json')==read(core.previous(run[0],run[2])/'init.json')
        hashes=core.verify_checkpoint(dest,age)
        i=LABEL(run,age)
        probe=out/'diagnostics'/f'{i}.json'
        assert read(probe)['state']==hashes['state']
        r=record(out,run,age)
        assert r['checksum']==hashes['policy']
        receipts={}
        for t,n in product(PANELS,(1,2)):
            verify_panel(out,t,n,i,r)
            receipts[f'{t}-{n}']=sha(data.receipt(out,t,n,i))
        sources[i]=dict(**hashes,probe=sha(probe),receipts=receipts,job=sha(dest/'job.json'))
    return sources


def attach(out):
    """Only after the depth coordinator commits completion. Never load its test scores."""
    done=read(II/'complete.json')
    assert done['protocol']==read(out/'protocol.json')['previous']==sha(II/'protocol.json')
    for k in ('verdict','interactions'):
        assert sha(II/f'{k}.json')==done[k]
    seal=read(II/'confirmation-lock.json')
    assert seal['protocol']==done['protocol'] and seal['selection']==sha(II/'selection.json')
    assert depth.MIX_B in seal['records']
    for p in core.BLOCKS:
        rec=core.spec(p,64,core.SEEDS[0])['parent']
        for stage,n in product(PANELS,(1,2)):
            src=data.receipt(II,stage,n,p)
            depth.copy_verified(src,data.receipt(out,stage,n,p),sha(src))
            verify_panel(out,stage,n,p,rec)
    for age in GRID:
        pool.tick()
        manifest=read(II/'rungs'/f'{age}.json')
        for rel,sig in manifest.items():
            assert '..' not in Path(rel).parts and not Path(rel).is_absolute()
            if rel.startswith(('diagnostics/','races/dev/','races/validation/')):
                depth.copy_verified(II/rel,out/rel,sig)
            else:
                assert rel.startswith('training/') and sha(II/rel)==sig
        data.freeze(out/'archive'/f'{age}.json',verify_age(out,age,depth.RUNS))
    data.freeze(out/'extension.json',dict(complete=sha(II/'complete.json'),
                roster=sha(II/'confirmation-lock.json'),new=list(map(list,NEW)),
                inherited={str(a):sha(out/'archive'/f'{a}.json') for a in GRID}))
