"""Freeze the native panels separately. Only layouts and published weight identifiers are read."""
from pathlib import Path
from .inventory import OUT, FX, O, S, F, ACCESS, read, checksum, check
from .provenance import digest
from .contracts import BASE

LIVING=2131400000
ATTACK=LIVING+1000
WIDE=LIVING+2000
ACCESS_FIRST=2131410000
GEOMETRY=2131000000
FOLLOW=2131010000
SD=2131100000
def replace(panel,first):
    return [dict(row,key=first+j) for j,row in enumerate(panel)]
def fresh_hurdles(first):
    return [dict(key=first+j,tier='ordinary' if j<96 else 'hard') for j in range(144)]

def prior_panels(book):
    groups={}
    for k,r in book['runs'].items():
        if r['kind']!='wide':continue
        for a in r['ages']:
            for split,n in [('dev',24),('independent',96)]:
                if split=='independent' and not (Path(r['original'])/f'independent-{a}.json').exists():continue
                g=groups.setdefault(f'wide/{a}/{split}',dict(mode='wide',count=n*4,split=split,
                                    first=WIDE if split=='independent' else 98611000,entries={}))
                g['entries'][k]={'run':k,'age':a}
    for j,p in enumerate(sorted((FX/'geometry-pilot').glob('seal-*.json'))):
        a=int(p.stem.split('-')[-1]);old=read(p)
        final=a==2*BASE
        check(old['split'],'later' if final else 'validation','geometry stage')
        entries={k:dict(run='geometry/'+k,age=a,original=v) for k,v in old['checkpoints'].items()}
        entries['frozen-parent']=dict(base=next(iter(entries.values()))['run'])
        groups['geometry/'+str(a)]=dict(mode='track',split='independent' if final else 'validation',
            sport='hurdles',line=24,cap=12,easy=False,count=144 if final else 48,seal=checksum(p),
            cases=fresh_hurdles(GEOMETRY) if final else 'geometry',entries=entries)
    for j,p in enumerate(sorted((FX/'followups').glob('*/seal-*.json'))):
        trial=p.parent.name
        a=int(p.stem.split('-')[-1]);independent='independent' in p.stem
        old=read(p); panel=old['scenarios']
        if independent:panel=replace(panel,FOLLOW+j*1000)
        check(len(panel),144 if independent else 72,'followup panel')
        running=trial in ('domain-randomization','warm-hpo')
        profiles={}
        for label,v in old['profiles'].items():
            if label=='frozen-parent':continue
            k=f'follow/{trial.removesuffix("-extend")}/{label}'
            src=p.parent/'runs'/label
            check(read(src/f'policy-{a}.json')['sha'],v,'followup source')
            profiles[label]=dict(run=k,age=a,original=v)
            if trial=='warm-hpo':profiles[label]['frozen']=str(src)
            else:check(a in book['runs'][k]['ages'],True,'registered followup age')
        profiles['frozen-parent']=dict(base=next(iter(profiles.values())),original=old['profiles']['frozen-parent'])
        groups[f'follow/{trial}/{p.stem}']=dict(mode='track',split='independent' if independent else 'dev',
            sport='running' if running else 'hurdles',line=50 if running else 24,easy=running,
            cap=(40 if trial=='warm-hpo' else 20) if running else 12,count=len(panel),seal=checksum(p),
            entries=profiles,cases=panel)
    index={r['checksum']:k for k,r in read(F/'shortlist.json')['records'].items() if not r.get('experiment')}
    series={}
    for p in sorted((S/'blocks').glob('*/*/seal-*.json')):
        if 'spring' in p.parent.parent.name:continue
        old=read(p);panel=old['scenarios'];n=int(p.stem[-1]);trial=str(p.parent.relative_to(S/'blocks'))
        independent='independent' in p.stem
        if independent:panel=replace(panel,SD+1000*series.setdefault(trial,len(series)))
        check(len(panel),176 if independent else 72,'SD native panel')
        groups[f'sd/{trial}/{p.stem}']=dict(mode='sd',split='independent' if independent else 'dev',
            sport='hurdles',line=24*n,cap=12*n,easy=False,count=len(panel),seal=checksum(p),
            entries={label:dict(i=index[v],original=v) for label,v in old['checkpoints'].items()},cases=panel)
    return groups

def access_panels(book):
    groups={}
    for idx,name in enumerate(ACCESS):
        path=O/('overnight-'+name)/'registration.json'
        check(checksum(path),book['access'][name]['registration'],'source registration')
        r=read(path)
        if name=='self-starts':
            specs=[(g,s,'whole' if g=='whole' else 'mixed',r['parent']) for s in r['seeds']
                   for g in ['whole',*r['banks']]]
        else:specs=[('donor',v['seed'],v['arm'],v['parent']) for v in r['jobs']]
        refs=dict(r.get('donors',{}))
        if name!='self-starts':refs.update({rec['name']:rec for *_,rec in specs})
        for split in ('development','independent'):
            entries={}
            independent=split=='independent'
            keys=list(range(ACCESS_FIRST+1000*idx,ACCESS_FIRST+1000*idx+24)) if independent else r['development']
            check(len(keys),len(r[split]),'native reset count')
            for tag,s,arm,rec in specs:
                for a in (r['ages'][-1:] if independent else r['ages']):
                    label=f'{s}-{arm if tag=="donor" else tag}'
                    location=('hurdle-access-v4/donor' if tag=='whole' else name+'/'+tag)
                    entries[f'{label}/{a}']=dict(label=label,source=rec,age=a,
                          relative=f'access/{location}/{s}-{arm}/age-{a:04}/policy.pt')
            entries.update({n:dict(label=n,source=v,age=None) for n,v in refs.items()})
            groups[name+'/'+split]=dict(mode='reset',study=name,count=len(keys)*4,keys=keys,
                                         split=split,entries=entries)
    return groups

def volume(g):
    return sum(q['count']*len(q['entries']) for q in g.values())
def signature(q,v):
    return digest([q['mode'],v,q['split'],q.get('cases'),q.get('keys'),q.get('line'),q.get('cap')])
