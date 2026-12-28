"""Rejudge fixed-distance fields in the two *separate* original registrations."""
from pathlib import Path
from .provenance import OUT,digest,check,checksum,semantics
from .inventory import FX,read,resolve,valid_source
from .ledger import Board

ROOT=OUT/'native/events'
V2=FX.parent/'fixed-distance-v2'
GROUPS=('biped-hurdles','biped-running','cat-hurdles','cat-running')

def fields(book,version):
    first=version=='v1'
    root=FX if first else V2
    reg=read(root/'registration.json')
    source={**reg['historical'],**reg['hpo'],**read(root/'historical-supplement.json')['entrants']} if first else reg['roster']
    primary=root if first else root/'primary'
    old=read(root/'shortlist.json')
    result={}
    for name in GROUPS:
        ids=sorted(f.stem for f in (primary/'dev'/name).glob('*.json') if '.' not in f.stem)
        refs=old['entrants' if first else 'primary'][name]
        check(set(reg['anchors'][name]+refs)-set(ids),set(),'original roster')
        result[name]=dict(records={i:resolve(book,source[i]) for i in ids},
                          anchors=reg['anchors'][name],references=refs,ids=ids,
                          primary=read(primary/'calibration.json')[name],
                          extended=None if first else reg['extended'][name])
    return dict(fields=result,registration=checksum(root/'registration.json'),source=checksum(root/'shortlist.json'),
                version=version,semantics=semantics())

def path(version):return ROOT/version
def freeze_stage(version,split,choices,previous):
    from fixed_race import study,benchmarks
    from finish_line.data import freeze
    src=path(version)
    counts={'dev':(('nominal',8),('ordinary',24)),'validation':(('nominal',12),('ordinary',36)),
            'independent':(('ordinary',128),('nominal',32),('hard',64))}
    panel=(study if version=='v1' else benchmarks).cases(split,counts[split])
    if split=='independent':
        start=2131600000+1000*(version=='v2')
        panel=[dict(q,key=start+j) for j,q in enumerate(panel)]
    f=src/(split+'.json')
    freeze(f,dict(panel=panel,choices=choices,roster=checksum(src/'roster.json'),previous=previous))
    dep=[]
    b=Board()
    with b.transaction():
        for group,ids in choices.items():
            for i in ids:
                for race in (('primary','extended') if version=='v2' and split=='independent' else ('primary',)):
                    task=f'events/{version}/{split}/{group}/{race}/{i}'
                    b.add(task,'event-race',51,dict(version=version,split=split,group=group,i=i,race=race,seal=checksum(f)),[previous])
                    dep.append(task)
        b.add(f'events/{version}/{split}','event-collect',34,dict(version=version,split=split,seal=checksum(f)),dep)
    return dict(sha=checksum(f),tasks=len(dep),races=len(panel)*len(dep))

def source(version,split,seal):
    root=path(version)
    f=root/(split+'.json')
    check(checksum(f),seal,'event lock')
    d=read(f);r=read(root/'roster.json')
    check(d['roster'],checksum(root/'roster.json'),'panel inputs')
    check(r['semantics'],semantics(),'event adapter')
    return d,r['fields']
def race_path(version,split,group,i,race):
    return path(version)/split/group/race/(i+'.json')
def race(version,split,group,i,race,seal):
    import time
    from .ancestry import beat
    from fixed_race import sim,lengths
    from tier1.common import save
    lock,all_fields=source(version,split,seal)
    field=all_fields[group]
    if i not in lock['choices'][group]:raise ValueError('outside sealed roster')
    r=field['records'][i];card=field[race]
    valid_source(r)
    target=race_path(version,split,group,i,race)
    if not target.exists():
        started=time.monotonic()
        predict=sim.load(r)
        rows=[]
        for j,case in enumerate(lock['panel']):
            if j%16==0:beat()
            k=case['key']; args=(case['tier'],card['easy'],None,None,card.get('repeats',1))
            if group.endswith('running'):
                row=sim.run(r,predict,k,lengths.running(k,*args),card['line'],card['cap'])
            else:
                plan=lengths.hurdles(k,r['body'],*args)
                row=sim.jump(r,predict,k,plan,card['cap'],line=card['line'],native_sensors=True)
            rows.append({**row,**case})
        save(target,dict(rows=rows,actor=r['checksum'],seal=seal,stamp=digest(rows),
                         seconds=time.monotonic()-started,adapter=semantics()))
    packet=read(target)
    check((packet['actor'],packet['seal'],packet['stamp'],packet['adapter']),
          (r['checksum'],seal,digest(packet['rows']),semantics()),'event receipt')
    return dict(sha=checksum(target),count=len(packet['rows']))

def collect(task,version,split,seal):
    from .ancestry import beat
    from fixed_race import study,report
    from finish_line.data import freeze
    from unittest.mock import patch
    lock,reg=source(version,split,seal)
    result={};next_ids={};proof={}
    for group,ids in lock['choices'].items():
        beat()
        for key in (('primary','extended') if version=='v2' and split=='independent' else ('primary',)):
            runs={}
            for i in ids:
                p=race_path(version,split,group,i,key);d=read(p)
                check((d['seal'],d['actor'],d['stamp'],d['adapter']),(seal,reg[group]['records'][i]['checksum'],
                      digest(d['rows']),semantics()),'fixed evaluation')
                check([dict(key=v['key'],tier=v['tier']) for v in d['rows']],lock['panel'],'all starts')
                proof[str(p.relative_to(ROOT))]=checksum(p)
                runs[i]=d['rows']
            reference=runs[reg[group]['anchors'][0]] if reg[group]['anchors'][0] in runs else runs[ids[0]]
            inputs=lambda z:[(r['key'],r['physics'],r['start'],r.get('sections'),r.get('layout')) for r in z]
            result[group+'-'+key]={}
            for i,rows in runs.items():
                check(inputs(rows),inputs(reference),'matched reset and course')
                result[group+'-'+key][i]={k:report.metric([x for x in rows if x['tier']==k]) for k in {x['tier'] for x in rows}}
            if split!='independent':
                with patch.object(study,'get',lambda root,s,g,i:runs[i]):
                    selected=study.shortlist(None,split,tuple(group.split('-')),ids,reg[group]['records'],reg[group]['anchors'])
                next_ids[group]=sorted(set(selected)|set(reg[group]['references']))
    out=path(version)/(split+'-verified.json')
    freeze(out,dict(eligible=next_ids,panels=result,receipts=proof,seal=seal))
    if split=='independent':return dict(sha=checksum(out),groups=len(result))
    return freeze_stage(version,'independent' if split=='validation' else 'validation',next_ids,task)
def run(task,kind,book,q):
    if kind=='event-start':
        from finish_line.data import freeze
        v=q['version']
        reg=fields(book,v)
        freeze(path(v)/'roster.json',reg)
        return freeze_stage(v,'dev',{k:r['ids'] for k,r in reg['fields'].items()},task)
    if kind=='event-race':return race(**q)
    if kind=='event-collect':return collect(task,**q)
    raise ValueError(kind)
