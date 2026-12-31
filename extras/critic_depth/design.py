"""New namespace. The completed campaigns are immutable input archives."""
from pathlib import Path

from archive_store import artifacts, workspace
from critic_study import core
from finish_line import data, practice
from fixed_race.lengths import SECOND_DRAW
from hpo.design import digest
from tier1.common import read, save, sha, safe_write, stamp, versions

PRIOR = workspace()/'rl-critic/extras/results/artifacts/critic-capacity-v1'
LOCAL = workspace()/'rl-depth-local'
START = core.END
END = 2*START
STEP = START//8
ADDED = tuple(range(START+STEP, END+1, STEP))
GRID = core.AGES+ADDED
KEY = 2_120_000_000
MIX_B = 'Mix2-B-speed0.1-gae0.995-kl0-209103-12582912'
RUNS = tuple(sorted((job for p in core.BLOCKS for job in core.jobs_for(p)),
                    key=lambda job: -job[1]))
assert len(set(RUNS)) == len(RUNS) == 21 and len(GRID)==15 and STEP % practice.STRIDE==0


def root():
    out=artifacts('critic-depth-v1')
    # archive_store provisions the shared parent. statvfs also needs the leaf.
    if out.is_symlink():
        raise RuntimeError('Study directory must be a real directory under the archive')
    out.mkdir(exist_ok=True)
    return out


def label(run, age):
    return core.label(*run,age)


def path(out, run):
    p,w,s = run
    return out/'training'/f'{p}-w{w}'/str(s)


def locate(out,p,w,s,age):
    return core.folder(PRIOR,p,w,s,age) if age<=START else path(out,(p,w,s))


def cases(stage,n):
    if stage not in core.STAGES:
        return core.cases(stage,n)
    return [dict(q,key=KEY+1000*core.STAGES.index(stage)+j)
            for j,q in enumerate(data.panel('validation',n))]


def check_keys():
    previous = {q['key'] for t in (*core.STAGES,'dev','validation') for q in core.cases(t,1)}
    previous.update(q['key'] for t in ('test0','test1','test2') for q in data.panel(t,1))
    raw = [q['key'] for t in core.STAGES for q in cases(t,1)]
    expanded = {k+d for k in raw for d in (0,SECOND_DRAW)}
    assert len(raw)==528 and len(expanded)==1056 and max(expanded)<2**31
    assert expanded.isdisjoint(k+d for k in previous for d in (0,SECOND_DRAW))
    # Above the old training, calibration, Spring and probe namespaces.
    assert min(expanded)>max(core.PROBE+15+SECOND_DRAW,max(previous)+SECOND_DRAW)


def copy_verified(src, dst, signature):
    if not dst.is_file():
        assert sha(src)==signature, src
        safe_write(dst,lambda f:f.write(src.read_bytes()))
    assert sha(dst)==signature, dst


def checked_job(run):
    src = locate(None,*run,START)
    job = read(src/'job.json')
    assert job==core.spec(*run)
    return job


def file_hashes():
    here=Path(__file__).resolve().parents[1]
    files=[*Path(__file__).parent.glob('*.py'),here/'critic_depth/README.md',
           *(here/'critic_study'/f for f in ['core.py','learning.py','confirm.py','route.py']),
           *(here/'finish_line'/f for f in ['pool.py','lease.py','data.py','confirm.py','selection.py'])]
    return {str(p.resolve().relative_to(here)):sha(p) for p in files if not p.name.startswith('test')}


def register(out):
    check_keys()
    old = read(PRIOR/'protocol.json')
    seal = read(PRIOR/'confirmation-lock.json')
    prior = {k:sha(PRIOR/(k+'.json')) for k in
             ('complete','protocol','extension','selection','confirmation-lock','confirmed-receipts')}
    assert all(seal[k]==prior[k] for k in ('protocol','extension','selection'))
    assert sha(PRIOR/'verdict.json')==read(PRIOR/'complete.json')['verdict']
    # Widening can qualify again. A sealed extension never gates the mandatory depth matrix.
    assert set(seal['identities'])==set(seal['records'])
    assert old['versions']==versions() and old['sources']==core.sources()
    origins = {}
    for run in RUNS:
        i=label(run,START)
        job=checked_job(run)
        src=locate(None,*run,START)
        hashes=core.verify_checkpoint(src,START)
        assert hashes['policy']==seal['records'][i]['checksum']
        assert read(PRIOR/'diagnostics'/f'{i}.json')['state']==hashes['state']
        origins[i]=dict(hashes,job=digest(job),init=sha(src/'init.json'),
                        metadata=sha(src/f'state-{START}.json'),source=str(src))
    metadata=dict(exploratory=True,decision='All originally executed widths continue independently of the corrected gate',
        prior=prior,origins=origins, training=old['sources'], code=file_hashes(), versions=versions(),
        primary='Paired width by additional training contrasts, exploratory, separate by parent and distance',
        start=START,end=END,grid=list(GRID),cases={t:cases(t,1) for t in core.STAGES},
        guards=old['guards'],training_stop=core.TRAIN_STOP,close=core.CLOSE,
        selection='Equal 15-age validation ranking with original parent guard and earliest tie break',
        reserve_gib=20,workers=20)
    manifest=out/'protocol.json'
    if manifest.exists():
        reg=read(manifest)
        assert {k:v for k,v in reg.items() if k not in ('at','revision')}==metadata
    else:
        save(manifest,dict(metadata,at=stamp(),revision=data.revision()))
    data.freeze(out/'extension.json',dict(exploratory=True,prior_gate=prior['extension'],
                extend=list(origins),additional=len(RUNS)*START))
    return read(manifest)


def import_history(out):
    # No v1 independent outcomes are imported. Only dev, validation and calibration.
    for age in core.AGES:
        manifest=read(PRIOR/'rungs'/f'{age}.json')
        assert len(manifest)==5*len(RUNS)
        for rel,sig in manifest.items():
            assert rel.startswith(('diagnostics/','races/dev/','races/validation/')) and '..' not in rel
            copy_verified(PRIOR/rel,out/rel,sig)
        data.freeze(out/'rungs'/f'{age}.json',manifest)
    for p in core.BLOCKS:
        for stage in ('dev','validation'):
            for n in (1,2):
                src=data.receipt(PRIOR,stage,n,p)
                rec=read(core.previous(p,core.SEEDS[0])/'job.json')['parent']
                core.verify_rows(PRIOR,stage,n,p,rec)
                copy_verified(src,data.receipt(out,stage,n,p),sha(src))


def seed_path(out, dest, run):
    src=locate(out,*run,START)
    origin=read(out/'protocol.json')['origins'][label(run,START)]
    job=checked_job(run)
    assert digest(job)==origin['job']
    data.freeze(dest/'job.json',job)
    for f,key in [('init.json','init'),(f'state-{START}.pt','state'),(f'state-{START}.json','metadata')]:
        copy_verified(src/f,dest/f,origin[key])
    return origin
