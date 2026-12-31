"""Frozen inference identities, shared evaluation keys and isolated output roots."""
from collections import defaultdict
from itertools import permutations, product
import json
from pathlib import Path
import subprocess

from archive_store import workspace, artifacts
from correction.provenance import VERSION, semantics, check, digest
from fixed_race import lengths, sim
from fixed_race.distill_hpo import scenarios
from fixed_race.study import hpo_roster, token
from tier1.common import read, save, sha, stamp, safe_write, versions

HOME=workspace()
LOCAL=HOME/'rl-final-local'
FX=HOME/'rl-fixed-distance/extras/results/artifacts'
HP=HOME/'rl-hpo/extras/results/artifacts/deadline-ppo-hpo-v1'
SD=(FX.resolve().parents[3]/'rl-distill-hpo/kl-v1')
SEEDS=(209101,209102,209103)
MID=1572864
SIZES=(1,2)
TIERS=('nominal','ordinary','hard')
DIA=('Living','Fast','Living2','Geometry','Grad')
CORE=(*DIA,'Wide','Noise','Spring','KL41','KL42','KL43','Control41','Control43')
REPAIR=('Ramp','Original','Preview','Full')
FIXED={'f994b79c8f4b':'Living','ffbca9f3546b':'Fast','798f6dba49':'Living2',
       '6a2748f1888c':'Geometry','7773c416':'Grad','e0e7f934':'Noise','09bce3b20d9d':'Wide',
       '259953799288':'Spring','69a0d2082118':'Original','c8811ad0b769':'Preview','2a8d66da51f3':'Full'}
PANEL=1896000000
DIAG=1908000000


def root():
    return artifacts('final-robustness-v1')


def revision():
    return subprocess.check_output(['git','rev-parse','HEAD'],cwd=Path(__file__).parent,text=True).strip()


def freeze(path, value):
    if path.exists():
        if read(path)!=json.loads(json.dumps(value)):
            raise ValueError(f'Seal mismatch {path}')
    else:
        save(path,value)


def panel(stage, n):
    if stage in ('dev','validation'):
        return scenarios(stage,'',n)
    assert stage in ('test0','test1','test2')
    return [dict(q,key=PANEL+int(stage[-1])*1000+i)
            for i,q in enumerate(scenarios('validation','',n))]


def layout(q):
    return lengths.hurdles(q['key'],'biped',q['tier'],False,None,None,q['repeats'])


def spacing(block,n,index):
    key=DIAG+block*100+index
    h=list(permutations((12,22,32)))[index%6]
    if block:
        import numpy as np
        h=tuple(int(v) for v in h+np.random.default_rng(key).integers(0,3,3))
    grid=[0]+[s*x for x in (.5,.75,1,1.125,1.25) for s in (-1,1)]
    offsets=[(x,) for x in grid] if n==1 else product((-1.25,0,1.25),repeat=2)
    for j,ds in enumerate(offsets):
        bars=[]
        for i,d in enumerate(ds):
            heights=h if i==0 else h[1:]+h[:1]
            bars.extend(zip((6.+21*i,13.+21*i+d,20.+21*i),heights))
        yield dict(key=key,layout=tuple(bars),tier='diagnostic',offsets=ds,
                   variant=f'{key}-{n}-{j}',repeats=n)


def identity(r):
    return token([VERSION,semantics(),r['checksum'],r['schema'],r['view'],r.get('activation','native'),
                  r['recipe'],bool(r.get('residual')),bool(r.get('weights'))])


def snapshot(p,name=None):
    job=read(p.parent/'job.json')
    info=read(p)
    base=job['parent']
    return dict(base,weights=str(p.with_suffix('.pt')),checksum=info['sha'],
                activation=job['cfg']['activation'],parent=base,group='continuation',
                residual=False,career=name or str(p.parent.relative_to(SD/'runs')),
                name=(name or str(p.parent.relative_to(SD/'runs')))+'@'+str(info['age']),
                age=info['age'],seed=job['seed'],kl=job.get('kl',0.))


def inventory():
    reg=read(FX/'fixed-distance-v2/registration.json')
    assert not read(FX/'fixed-distance-v2/primary/calibration.json')['biped-hurdles']['easy']
    records={}
    aliases=defaultdict(list)
    ids={}
    def add(r,label=None):
        if r['body']!='biped' or r.get('sport','hurdles')!='hurdles':
            return
        sig=identity(r)
        label=label or next((v for k,v in FIXED.items() if r['checksum'].startswith(k)),None)
        if r['name']=='hurdle-ramp-206101-f5d811e922f83f@6291456':
            label='Ramp'
        i=ids.setdefault(sig,label or sig[:20])
        if i in records:
            assert identity(records[i])==sig
        else:
            records[i]=r
        if r['name'] not in aliases[i]:
            aliases[i].append(r['name'])
    # Include the unselected careers. Keep the old shortlist out of this filter.
    for r in reg['roster'].values():
        if r['view'].startswith(('academy','clinic:')) or r['checksum'][:12] in FIXED or r['group'].startswith('frozen-'):
            add(r)
    for r in hpo_roster(HP,{})[0].values():
        add(r)
    for p in sorted((SD/'runs').glob('*/*/*/policy-*.json')):
        family,arm,seed,_=p.relative_to(SD/'runs').parts
        if family not in ('wide','geometry-randomized','living-randomized') or not p.with_suffix('.pt').exists():
            continue
        label=None
        if family=='living-randomized' and p.stem=='policy-6291456' and arm in ('k0.500000-lr1.00','k0.000000-lr1.00'):
            if arm.startswith('k0.5'):
                label='KL'+seed[-2:]
            elif seed!='208042':
                label='Control'+seed[-2:]
        add(snapshot(p),label)
    # Some first-grid weights live in v1 only.
    for p in sorted((FX/'fixed-distance-v1/followups').glob('prior-policy-kl*/runs/*/policy-*.json')):
        if p.with_suffix('.pt').exists():
            add(snapshot(p,'legacy-'+p.parents[2].name+'-'+p.parent.name))
    missing=set(CORE+REPAIR)-records.keys()
    assert not missing,missing
    return records,aliases


def interpolate(path, records):
    import torch
    from hpo.fit import checkpoint_actor_source, ACTOR_PREFIXES
    a,b=[checkpoint_actor_source(records[k]) for k in ('Living','Fast')]
    assert records['Living']['recipe']==records['Fast']['recipe']
    for i in (1,2,3):
        p=path/f'mix{i}.pt'
        weights={k:torch.lerp(v,b[k],i/4) for k,v in a.items() if k.startswith(ACTOR_PREFIXES)}
        if not p.exists():
            safe_write(p,lambda f:torch.save(dict(policy=weights,moments=None),f))
        chk=torch.load(p,weights_only=True,map_location='cpu')['policy']
        assert all(torch.equal(chk[k],v) for k,v in weights.items())
        records[f'Mix{i}']=dict(records['Fast'],name=f'Living interpolation {i}/4',group='mix',
                                 weights=str(p),checksum=sha(p),career='mix',age=i)


def reusable():
    # Legacy inputs cannot certify which implementation produced their rows.
    return {}


def verify(packet, r, cases, n):
    check(packet.get('adapter'), VERSION, 'adapter')
    check(packet.get('semantics'), semantics(), 'semantics')
    check(packet.get('identity'), identity(r), 'evaluation identity')
    check(packet.get('checkpoint'), r['checksum'], 'policy')
    check(packet.get('panel'), digest(cases), 'case list')
    check(packet.get('row_hash'), digest(packet['rows']), 'rows')
    for row,q in zip(packet['rows'],cases,strict=True):
        check(digest({k:row[k] for k in q}),digest(q),'scenario')
        check(row['distance'],24*n,'distance')
        check(digest(row['layout']),digest(q['layout'] if 'layout' in q else layout(q)),'course')
    return packet['rows']


def receipt(out,stage,n,i):
    return out/'races'/stage/str(n)/f'{i}.json'


def rows(out,stage,n,i):
    return read(receipt(out,stage,n,i))['rows']


def evaluate(out,stage,n,i,r,source=None):
    from time import monotonic
    start=monotonic()
    path=receipt(out,stage,n,i)
    diagnostic=stage.startswith('gap')
    if diagnostic:
        block,index=map(int,stage[3:].split('-'))
        cases=list(spacing(block,n,index))
    else:
        cases=panel(stage,n)
    if source:
        expected=read(source.with_suffix('.proof'))['sha']
        check(sha(source),expected,'source checksum')
        results=verify(read(source),r,cases,n)
        for row,q in zip(results,cases,strict=True):
            assert all(row[k]==v for k,v in q.items())
            assert row['distance']==24*n and row['layout']==[list(b) for b in layout(q)]
    else:
        act=sim.load(r)
        results=[]
        for q in cases:
            bars=q['layout'] if diagnostic else layout(q)
            z=sim.jump(r,act,q['key'],bars,12*n,line=24*n,native_sensors=True,diagnostics=diagnostic)
            results.append({**z,**q})
    save(path,dict(at=stamp(),id=i,identity=identity(r),checkpoint=r['checksum'],adapter=VERSION,
                   worker_seconds=monotonic()-start,source=str(source) if source else None,
                   source_sha=sha(source) if source else None,rows=results,
                   semantics=semantics(),panel=digest(cases),row_hash=digest(results)))
    freeze(path.with_suffix('.proof'),dict(sha=sha(path)))
    return len(results)
