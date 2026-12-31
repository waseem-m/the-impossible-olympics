"""Build once from released identities and training receipts. No test-bank traversal."""
from pathlib import Path
from collections import Counter
from .provenance import LOCAL,OUT,checksum,check,digest
from .contracts import BASE,START,REFS,SPRING,LIVING,ORIGINAL,SEEDS,GRID,branch
import json
HOME=LOCAL.parent
def archive(name):
    return HOME/name/'extras/results/artifacts'
F=archive('rl-final')/'final-robustness-v1'
T=archive('olympic-tier1')/'tier1-v1/living/biped'
G=archive('rl-hpo')/'deadline-ppo-hpo-v1'
FX=archive('rl-fixed-distance')/'fixed-distance-v1'
S=Path('/mnt/shared/Project_in_RL/rl-distill-hpo/kl-v1')
O=archive('rl-overnight')
PREVIOUS={'Final':F,'I':archive('rl-critic')/'critic-capacity-v1','II':archive('rl-depth')/'critic-depth-v1',
          'III':archive('rl-matrix')/'critic-matrix-v1'}
ACCESS=('hurdle-access-v4','self-starts','academy-access')
def read(p):return json.loads(p.read_bytes())
def frozen_source(j):
    return Path(j['weights']) if j.get('weights') else HOME/j['path']
def valid_source(r):
    path=frozen_source(r)
    check(checksum(path),r['checksum'],'source weights '+str(path))
    return path

def plans():
    rows={};receipts={}; aliases={}
    def add(k,kind,path,ages,rank,requires=None):
        j=read(path/'job.json')
        keys=sorted(ages)
        if not keys:raise ValueError(str(path))
        rows[k]=dict(kind=kind,job=j,original=str(path),archive=checksum(path/'job.json'),
            ages=keys,rank=rank,requires=requires or [])
        for a in keys:
            p=path/f'policy-{a}.json'
            if p.exists():aliases[str(p.with_suffix('.pt').resolve())]=[k,a]
    for p in sorted((G/'runs').glob('wide-*/job.json')):
        d=p.parent
        # Only registered or already-in-flight work at the inventory freeze.
        ages={int(f.stem[7:]) for f in d.glob('policy-*.json')}
        if (d/'progress.json').exists():
            a=read(d/'progress.json')['age']
            if not ages or a>max(ages):ages.add(next(a0 for a0 in [BASE,2*BASE,4*BASE] if a0>=a))
        add('generic/'+d.name,'wide',d,ages,44)
    for p in sorted((FX/'geometry-pilot').glob('runs/*/job.json')):
        add('geometry/'+p.parent.name,'geometry',p.parent,[BASE,2*BASE],14)
    for name in ('prior-policy-kl','terminal-pace','competence-curriculum','learned-layout-rival','domain-randomization'):
        for p in sorted((FX/'followups'/name).glob('runs/*/job.json')):
            j=read(p)
            ages=[BASE,2*BASE] if j['family']=='wide' else [900000,1800000]
            k='follow/'+name+'/'+p.parent.name
            extended=FX/'followups'/(name+'-extend')/'runs'/p.parent.name
            if extended.exists():
                check(j,read(extended/'job.json'),'continuation job')
                ages.append(4*BASE)
                aliases[str((extended/f'policy-{4*BASE}.pt').resolve())]=[k,4*BASE]
            needs=[]
            if j.get('rival'):
                ref=Path(j['rival'])
                check(checksum(ref/'policy.pt'),j['rival_sha'],'layout rival')
                needs=['tier/'+ref.name]
            add(k,'follow',p.parent,ages,38,needs)
    for p in sorted((S/'runs').glob('*/*/*/job.json')):
        family,block,seed,_=p.relative_to(S/'runs').parts
        j=read(p)
        if family=='spring-running':
            check(j['parent']['checksum'],SPRING,'native Spring')
            check(j['teacher']['checksum'],SPRING,'unchanged Spring teacher')
            check(j['parent']['recipe']['task'],'walk','no gauge channels')
            valid_source(j['parent'])
            receipts[str(p)]=dict(sha=checksum(p),reuse='T6 / native 413-D Spring. No bars or active strength channel.',
                                 actor=checksum(p.parent/'policy-1800000.pt'))
            continue
        if family not in ('wide','geometry-randomized','living-randomized'):raise ValueError(family)
        check(j['parent']['checksum'],j['teacher']['checksum'],'paired teacher')
        rank=28
        needs=[]
        if family=='living-randomized':
            check(j['parent']['checksum'],LIVING,'original teacher')
            needs=['tier/74112-randomized']
            if (block,int(seed)) in [v[:2] for v in REFS.values()]:rank=4
        if family=='geometry-randomized':
            needs=['prior/geometry/207733-randomized/1572864']
            check(aliases[str(frozen_source(j['parent']).resolve())],['geometry/207733-randomized',BASE],'geometry ancestor')
        ages=[int(f.stem[7:]) for f in p.parent.glob('policy-*.json')]
        add('sd/'+family+'/'+block+'/'+seed,'sd',p.parent,ages,rank,needs)
    for name,(block,seed,age,job,actor) in REFS.items():
        k=f'sd/living-randomized/{block}/{seed}'
        q=rows[k]
        check(q['archive'],job,name+' config')
        check(checksum(Path(q['original'])/f'policy-{age}.pt'),actor,name+' ancestor')
        check((q['job']['kl'],q['job']['seed'],q['job']['cfg']['lr_mult']),(0.,seed,.5 if name=='Fast' else 1.),name)
    check(len(receipts),6,'Spring-running careers')
    check(read(T/'calibration/decision.json')['selected']['sha'],SPRING,'living calibration')
    tier={}; motors={}
    for seed in (74111,74112,74113):
        for arm in ('ordinary','adversarial','randomized'):
            i=f'{seed}-{arm}'
            path=T/'motor'/i
            m=read(path/'done.json')
            check(m['parent'],SPRING,'Living inherited source')
            check(m['actor'],checksum(path/'update-48.pt'),'Living assignment')
            motors[m['actor']]=i
            tier[i]=dict(sha=m['actor'],parent=m['parent'],method=m['method'],seed=seed,decisions=m['decisions'])
    check(motors[LIVING],'74112-randomized','Living donor')
    originals={}
    for group in ORIGINAL:
        for seed in SEEDS:
            p=F/'training'/group/str(seed)/'job.json'
            j=read(p)
            check(j['seed'],seed,'registered Final seed')
            originals[group+'/'+str(seed)]=dict(job=j,sha=checksum(p))
    counts=Counter(v['kind'] for v in rows.values())
    access={};ancestors={}
    for name in ACCESS:
        p=O/('overnight-'+name)/'registration.json'
        v=read(p)
        access[name]=dict(registration=checksum(p),ages=v['ages'],rows=4 if name=='self-starts' else len(v['jobs']))
        for parent in [*[x['parent'] for x in v.get('jobs',[])],*v.get('donors',{}).values(),*([v['parent']] if 'parent' in v else [])]:
            ancestors[parent['name']]=dict(checksum=parent['checksum'],path=str(valid_source(parent)))
    core=sum(len(branch(u)) for u in ('Final','I','III'))
    deep=len(branch('II'))+len(branch('III'))
    points=core*7+deep*8
    check((core,deep,points),(42,27,510),'mandatory cohorts')
    total=sum(max(v['ages']) for v in rows.values())+sum(v['decisions'] for v in tier.values())
    total+=sum(v['rows']*v['ages'][-1]*(2048 if k=='academy-access' else 4096) for k,v in access.items())
    total+=(core+deep)*START
    summary=dict(counts=dict(counts),tier=len(tier),access=sum(v['rows'] for v in access.values()),
                 core=core,deep=deep,points=points,decisions=total)
    return dict(summary=summary,tier=tier,motors=motors,access=access,ancestors=ancestors,final=originals,
        runs=rows,aliases=aliases,reuse=receipts,protocols={k:checksum(p/'protocol.json') for k,p in PREVIOUS.items()})

def prior_run(k):return OUT/'ancestry'/k
def tier_root():return OUT/'ancestry/tier'
def replacement(book,j):
    src=j['checksum']
    if src in book['motors']:
        return tier_root()/'motor'/book['motors'][src]/'update-48.pt'
    if j.get('weights'):
        origin=book['aliases'].get(str(frozen_source(j).resolve()))
        if origin:return prior_run(origin[0])/f'policy-{origin[1]}.pt'

def resolve(book,j):
    path=replacement(book,j)
    if not path:
        valid_source(j)
        return j
    if path.suffix!='.pt' or not path.is_relative_to(OUT):raise ValueError(path)
    if path.stem.startswith('policy-'):
        check(checksum(path),read(path.with_suffix('.json'))['sha'],'new checkpoint')
    else:
        check(checksum(path),read(path.parent/'done.json')['actor'],'new donor')
        return dict(j,path=str(path),checksum=checksum(path),source_v1=j['checksum'])
    return dict(j,weights=str(path),checksum=checksum(path),source_v1=j['checksum'])
