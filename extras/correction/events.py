"""Rejudge fixed-distance fields in the two *separate* original registrations."""
from .coverage import support
from .provenance import OUT,digest,check,checksum,semantics
from .inventory import FX,read,resolve,valid_source
from .ledger import Board

ROOT=OUT/'native/events'
V2=FX.parent/'fixed-distance-v2'
GROUPS=('biped-hurdles','biped-running','cat-hurdles','cat-running')

# Only these two exact actor hashes are the Stage 2, 256-command deployment.
# Keep the historical registration as-is. Correct the new sealed inventory only.
CATS={
    'b0a8518731ac8a03215188347e1788fc09170eb5b48461105bd7b45a88b09c88':
        ('Atlas','d3eaa1faaea692d4a00968365139441db4a3bdab272a93761e942061e4987ed2'),
    '0134b333052571acd8810a0d712572bc44b7f1cb071ae5097b489a7e7673238d':
        ('Jolt','d204bcdb8b80e236b4aa65bb877460fb0ad079941a6f5fb3d746abc11e3d490a')}

def native_record(rec):
    from .inventory import HOME
    if rec['checksum'] not in CATS:return rec
    name,sha=CATS[rec['checksum']]
    source=HOME/'runs'/name
    check((rec['body'],rec['schema'],rec['source']),('cat','tier1',name),'historical entrant')
    check(checksum(source/'512.pt'),rec['checksum'],'round 512 actor')
    check(checksum(source/'metrics.csv'),sha,'source steps')
    return dict(rec,legacy_clock=256,lifetime=512*1536,
                provenance412=dict(original_lifetime=rec['lifetime'],round=512,metrics=sha,
                                   clock='256 commands, then zero on both lengths'))

def native_actor(rec,predict):
    if rec['checksum'] not in CATS:return predict
    check(rec['legacy_clock'],256,'original Cat clock')
    def act(obs):
        x=obs.copy()
        x[-1]=max(0.,1.-act.step/256)
        act.step+=1
        return predict(x)
    act.step=0
    return act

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
        long=[] if first else old['extended'][name]
        check(set(reg['anchors'][name]+refs+long)-set(ids),set(),'original roster')
        result[name]=dict(records={i:native_record(resolve(book,source[i])) for i in ids},
                          anchors=reg['anchors'][name],references=refs,extended_references=long,ids=ids,
                          primary=read(primary/'calibration.json')[name],
                          extended=None if first else reg['extended'][name])
    return dict(fields=result,registration=checksum(root/'registration.json'),source=checksum(root/'shortlist.json'),
                version=version,semantics=semantics())

def path(version):return ROOT/version
def extended(ids,runs,field):
    """Reproduce fixed_race.benchmarks.main's independent extended shortlist."""
    from fixed_race.study import score_tuple
    observed=[(score_tuple(runs[i]),i) for i in ids]
    observed=[r for r in observed if r[0] is not None]
    top={max(observed,key=lambda x:(x[0][axis],x[0][0]))[1] for axis in (0,2)} if observed else set()
    strong=[x for x in observed if x[0][0]>=.60]
    if strong:top.add(max(strong,key=lambda x:x[0][1])[1])
    anchors=field['anchors']
    named={'Switch','Flux','Spring','horizon/wide/1536','cat-running 67112-T8','sprint/pace/896'}
    return sorted(top|set(anchors[:1])|{i for i in ids if i in anchors and field['records'][i]['name'] in named})

def entrants(eligible,fields,independent):
    # Earlier finalists can supply comparison rows, never a slot in selection.
    choices={};extra={}
    for race,groups in eligible.items():
        tag='references' if race=='primary' else 'extended_references'
        choices[race]={};extra[race]={}
        for group,ids in groups.items():
            previous=fields[group][tag] if independent else []
            extra[race][group]=sorted(set(previous)-set(ids))
            choices[race][group]=sorted(set(ids)|set(previous))
    return choices,extra

def freeze_stage(version,split,eligible,previous):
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
    choices,extra=entrants(eligible,read(src/'roster.json')['fields'],split=='independent')
    freeze(f,dict(panel=panel,choices=choices,eligible=eligible,comparators=extra,
                  roster=checksum(src/'roster.json'),previous=previous))
    seal=checksum(f)
    dep=[]
    b=Board()
    with b.transaction():
        for race,groups in choices.items():
            for group,ids in groups.items():
                for i in ids:
                    task=f'events/{version}/{split}/{group}/{race}/{i}'
                    b.add(task,'event-race',51,dict(version=version,split=split,group=group,i=i,race=race,seal=seal),[previous])
                    dep.append(task)
        b.add(f'events/{version}/{split}','event-collect',34,dict(version=version,split=split,seal=seal),dep)
    return dict(sha=seal,tasks=len(dep),races=len(panel)*len(dep))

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
    if i not in lock['choices'][race][group]:raise ValueError('outside sealed roster')
    r=field['records'][i];card=field[race]
    valid_source(r)
    target=race_path(version,split,group,i,race)
    if not target.exists():
        started=time.monotonic()
        policy=sim.load(r)
        rows=[]
        for j,case in enumerate(lock['panel']):
            if j%16==0:beat()
            predict=native_actor(r,policy)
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
    if split!='independent':next_ids['primary']={}
    if split=='validation' and version=='v2':next_ids['extended']={}
    expected,extra=entrants(lock['eligible'],reg,split=='independent')
    check((lock['choices'],lock['comparators']),(expected,extra),'separate comparison roles')
    poses={}
    for key,groups in lock['choices'].items():
        for group,ids in groups.items():
            beat()
            matched={}
            runs={}
            for i in ids:
                p=race_path(version,split,group,i,key);d=read(p)
                check((d['seal'],d['actor'],d['stamp'],d['adapter']),(seal,reg[group]['records'][i]['checksum'],
                      digest(d['rows']),semantics()),'fixed evaluation')
                support(d['rows'],lock['panel'],matched,(*group.split('-'),reg[group][key]))
                for row in d['rows']:
                    ident=(group,row['tier'],row['key'])
                    check(row['start'],poses.setdefault(ident,row['start']),'cross-length pose')
                proof[str(p.relative_to(ROOT))]=checksum(p)
                runs[i]=d['rows']
            result[group+'-'+key]={}
            for i,rows in runs.items():
                result[group+'-'+key][i]={k:report.metric([x for x in rows if x['tier']==k]) for k in {x['tier'] for x in rows}}
            if split!='independent':
                with patch.object(study,'get',lambda root,s,g,i:runs[i]):
                    selected=study.shortlist(None,split,tuple(group.split('-')),ids,reg[group]['records'],reg[group]['anchors'])
                next_ids['primary'][group]=selected
                if 'extended' in next_ids:
                    next_ids['extended'][group]=extended(selected,runs,reg[group])
    out=path(version)/(split+'-verified.json')
    freeze(out,dict(eligible=lock['eligible'],comparators=lock['comparators'],next_eligible=next_ids,
                    panels=result,receipts=proof,seal=seal))
    if split=='independent':return dict(sha=checksum(out),verified=checksum(out),groups=len(result))
    return dict(freeze_stage(version,'independent' if split=='validation' else 'validation',next_ids,task),
                verified=checksum(out))
def run(task,kind,book,q):
    if kind=='event-start':
        from finish_line.data import freeze
        v=q['version']
        reg=fields(book,v)
        freeze(path(v)/'roster.json',reg)
        return freeze_stage(v,'dev',dict(primary={k:r['ids'] for k,r in reg['fields'].items()}),task)
    if kind=='event-race':return race(**q)
    if kind=='event-collect':return collect(task,**q)
    raise ValueError(kind)
