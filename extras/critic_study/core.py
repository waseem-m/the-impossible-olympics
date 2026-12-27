"""Registered contrasts. Control files are always opened read-only."""
from datetime import datetime
from pathlib import Path
import time

from archive_store import artifacts, workspace
from finish_line import data, practice
from finish_line.research import plan_id
from fixed_race.adaptive import TRAIN_STOP
from fixed_race.study import CLOSE
from hpo.design import TZ, digest
from tier1.common import read, save, sha, stamp, versions

LOCAL = workspace()/'rl-critic-local'
OLD = workspace()/'rl-final/extras/results/artifacts/final-robustness-v1'
SEEDS = data.SEEDS
AGES = practice.AGES
END = AGES[-1]
BLOCKS = {'Mix2': ('C', (128, 256)), 'Fast': ('B', (128,)), 'Living2': ('C', (128,))}
TARGET = datetime(2026, 12, 29, tzinfo=TZ).timestamp()
PROBE = 2070000000
TEST = 2100000000
STAGES = ('fresh0', 'fresh1', 'fresh2')


def root():
    return artifacts('critic-capacity-v1')


def previous(parent, seed):
    return OLD/'training'/plan_id(parent, BLOCKS[parent][0])/str(seed)


def label(parent, width, seed, age):
    return f'{parent}-w{width}-{seed}-{age}'


def folder(out, parent, width, seed, age):
    if width == 64 and age <= END:
        return previous(parent, seed)
    return out/'training'/f'{parent}-w{width}'/str(seed)


def cases(stage, n):
    if stage in ('dev', 'validation'):
        return data.panel(stage, n)
    k = STAGES.index(stage)
    return [dict(x, key=TEST+1000*k+i) for i, x in enumerate(data.panel('validation', n))]


def jobs_for(parent):
    for width in (64, *BLOCKS[parent][1]):
        for s in SEEDS:
            yield parent, width, s


def spec(parent, width, seed):
    old = read(previous(parent, seed)/'job.json')
    assert old['seed'] == seed and old['arm'] == BLOCKS[parent][0]
    assert old['cfg']['actor'] == old['cfg']['critic'] == 64
    return dict(old, cfg=dict(old['cfg'], critic=width))


def verify_checkpoint(path, age):
    cost = read(path/f'cost-{age}.json')
    assert age == cost['age']
    for tag in ('policy', 'state'):
        meta = read(path/f'{tag}-{age}.json')
        assert age == meta['age'] and sha(path/f'{tag}-{age}.pt') == meta['sha']
        if tag == 'policy':
            assert cost['policy_sha'] == meta['sha'] and meta['commands'] == age
    return dict(policy=cost['policy_sha'], state=meta['sha'], cost=sha(path/f'cost-{age}.json'))


def sources():
    # The training implementation should be identical to the controls' worktree.
    files = ['finish_line/practice.py', 'fixed_race/interventions.py', 'fixed_race/sim.py',
             'fixed_race/lengths.py', 'hpo/fit.py', 'hpo/design.py', 'tier1/obstacles.py']
    here = Path(__file__).resolve().parents[1]
    hashes = {f: sha(here/f) for f in files}
    assert hashes == {f: sha(OLD.parents[2]/f) for f in files}
    return hashes


def register(out):
    manifest = out/'protocol.json'
    hashes = sources()
    if manifest.exists():
        r = read(manifest)
        assert r['sources'] == hashes and r['versions'] == versions()
        assert r['code'] == study_code()
        return r
    archive = {}
    for parent, (arm, _) in BLOCKS.items():
        for seed in SEEDS:
            p = previous(parent, seed)
            job = spec(parent, 64, seed)
            assert job == practice.spec(job['parent'], seed, arm)
            archive[f'{parent}-{seed}'] = dict(job=digest(job), actor=read(p/'init.json')['actor'],
                parent=job['parent']['checksum'], updates=sha(p/'updates.jsonl'),
                checkpoints={str(a): verify_checkpoint(p, a) for a in AGES})
    old = read(OLD/'protocol.json')
    assert old['adapter'] == data.VERSION and old['versions'] == versions()
    r = dict(at=stamp(), revision=data.revision(), versions=versions(), sources=hashes,
             code=study_code(), origin=old['revision'], archive=archive,
             primary='Mix2-C 128 vs 64 at 12582912, paired by seed, ordinary both distances',
             selection='one per seed/width on seven validation ages with a frozen-parent guard',
             extension='development only, 2 of 3 improving, paired extension to 2x, seal before fresh',
             guards='97.5% paired intervals, joint>=20, -5pp/-3%, nominal -5pp, hard warning',
             preregistered='See critic_study/README.md and code at revision',
             blocks=BLOCKS, seeds=SEEDS, ages=AGES, probe=PROBE, stop=TRAIN_STOP, close=CLOSE,
             cases={s: cases(s, 1) for s in STAGES})
    save(manifest, r)
    return read(manifest)


def study_code():
    return {p.name: sha(p) for p in Path(__file__).parent.glob('*.py') if p.name not in
            ('test_study.py', 'report.py', 'service.py')}


def old_id(p, s, a):
    return f'{plan_id(p, BLOCKS[p][0])}-{s}-{a}'


def source_for(i, rec, stage, n):
    src = data.receipt(OLD, stage, n, i)
    if not src.exists():
        return None
    d = read(src)
    assert d['checkpoint'] == rec['checksum'] and d['identity'] == data.identity(rec)
    assert d['adapter'] == data.VERSION
    return src


def evaluate(out, stage, n, i, record, src=None, *, panel=cases):
    if stage in ('dev', 'validation'):
        return data.evaluate(out, stage, n, i, record, src)
    # Never use the active campaign's confirmation keys, outcomes or selection code.
    seal = read(out/'confirmation-lock.json')
    assert seal['identities'][i] == data.identity(record)
    assert seal['extension'] == sha(out/'extension.json') and stage in STAGES and not src
    start = time.monotonic()
    act = data.sim.load(record)
    results = []
    for q in panel(stage, n):
        z = data.sim.jump(record, act, q['key'], data.layout(q), 12*n,
                          line=24*n, native_sensors=True)
        results.append({**z, **q})
    save(data.receipt(out, stage, n, i), dict(at=stamp(), id=i, identity=data.identity(record),
         checkpoint=record['checksum'], adapter=data.VERSION, worker_seconds=time.monotonic()-start,
         lock=sha(out/'confirmation-lock.json'), rows=results,semantics=data.semantics(),
         panel=data.digest(panel(stage,n)),row_hash=data.digest(results)))
    data.freeze(data.receipt(out,stage,n,i).with_suffix('.proof'),
                dict(sha=sha(data.receipt(out,stage,n,i))))


def verify_rows(out, stage, n, i, record, *, panel=cases):
    path = data.receipt(out, stage, n, i)
    packet = read(path)
    data.check(sha(path), read(path.with_suffix('.proof'))['sha'], 'receipt digest')
    data.verify(packet,record,panel(stage,n),n)
    assert packet['adapter'] == data.VERSION and packet['identity'] == data.identity(record)
    assert packet['checkpoint'] == record['checksum'] and packet['id'] == i
    if stage in STAGES:
        assert packet['lock'] == sha(out/'confirmation-lock.json')
    for r, q in zip(packet['rows'], panel(stage, n), strict=True):
        assert all(r[k] == v for k, v in q.items())
        assert r['distance'] == 24*n and r['layout'] == [list(b) for b in data.layout(q)]
    return packet['rows']
