"""One status timer, no computation leases. SQL, not a worker, guards every new claim."""
from pathlib import Path
import json,time
from . import admission
from .ledger import Board,atomic,keyfile
from .provenance import LOCAL,OUT,EXTRAS,checksum,digest,check
from .inventory import read
from .contracts import STUDIES
HOME=LOCAL/'r41'
ACTIVE=HOME/'active.json'
GATES={
    'G1':['core/physics','core/races','core/critics'],
    'G2':['release/unit-journal','core/pilot','core/ancestry'],
    'G3':['release/unit-integrity','release/unit-repairs412'],
    'G4':['release/unit-native412','release/unit-seal412','release/unit-graph','release/unit-integration','release/unit-pipeline'],
    'G5':['release/unit-bind412','release/unit-admission','release/unit-slots','release/unit-guard'],
    'G6':['proof/chain-negative'],
    'G7':['proof/chain-positive'],
    'G8':['export/unit-stats412','export/unit-closeout','release/unit-delivery'],
    'G9':['visual/unit-player41'],
    'G10':['release/unit-interfaces','release/unit-science']
}

def build_info():
    cfg=read(ACTIVE)
    check(cfg['path'],str(EXTRAS),'isolated build')
    if not cfg.get('all'):raise ValueError('staged deployment')
    for p,sha in cfg['files'].items():check(checksum(EXTRAS/p),sha,p)
    check(checksum(OUT/'protocol.json'),cfg['protocol'],'registration')
    check(checksum(OUT/'lineage.json'),cfg['lineage'],'lineage')
    check(checksum(OUT/'gates.json'),cfg['prior_gates'],'prior gates')
    return cfg

def receipt(b,task):
    r=b.db.execute('SELECT * FROM task WHERE id=?',(task,)).fetchone()
    if not r or r['status']!='done':return None
    path=keyfile(LOCAL/'receipts',task,'.json')
    check(checksum(path),r['receipt'],'gate receipt '+task)
    d=read(path)
    check((d['token'],d['task']),(r['token'],task),'receipt attempt')
    return d['result'],r['receipt']

def verify_launch(answer,config,home):
    # Never substitute the active manifest for the executable at admission.
    launch=answer['launch']
    file=home/'builds'/(launch+'.json')
    check(checksum(file),launch,'original launch')
    cfg=read(file)
    check(cfg['head'],answer['head'],'verified head')
    required={'correction/checks.py','correction/worker.py','correction/release.py',
              'correction/guard.py','correction/provenance.py'}
    name=answer['name']
    if name.startswith('unit-'):required.add('correction/test_'+name[5:]+'.py')
    if name.startswith('chain-'):required.update({'correction/chain.py','correction/studies.py',
        'correction/evidence.py','correction/stats412.py','correction/presentation.py'})
    if not required<=set(answer['dependencies']):raise ValueError('incomplete dependencies')
    for item in answer['dependencies']:
        check(cfg['files'][item],config['files'][item],'changed gate dependency '+item)
    return True

def task_name(key,config):
    if key.startswith('proof/') and key not in config['tasks']:return 'audit41/'+key
    return 'audit41/'+config['tasks'][key]+'/'+key.split('/')[-1]

def verify_gate(b,key,config):
    task=task_name(key,config)
    pair=receipt(b,task)
    if not pair:return None
    d,sha=pair
    saved=read(keyfile(LOCAL/'receipts',task,'.json'))
    check((saved['source_manifest'],saved['source_head']),(d['launch'],d['head']),'launch record')
    verify_launch(d,config,HOME)
    name=key.split('/')[-1]
    check(d['name'],name,'gate name')
    check(d['semantics'],config['semantics'],'verified scientific revision')
    check(d['writer'],config['writer'],'writer')
    v=d['result']
    if name.startswith('chain-'):
        route=name.split('-')[1]
        check(v['route'],route,'decision route')
        check(set(v['verified']),set(STUDIES),'complete reduced campaign')
        if not v['interrupted'].startswith('confirm/'):raise ValueError('restart missing')
        for stage,h in v['verified'].items():
            f=HOME/('pipeline-'+route)/'studies'/stage/'complete.json'
            check(checksum(f),h,'mini handoff')
            p=read(f)
            check(checksum(f.with_name('verdict.json')),p['verdict'],'mini verdict')
    elif name=='pilot':
        check(set(v['pairs']),{'64','128','256'},'width controls')
        check(len(set(digest(e['rollout']) for e in v['pairs'].values())),1,'pilot parity')
    elif name=='ancestry':
        check(v['motor'],'identical','resume')
        check(len(v['paired']),4,'ancestry')
    else:
        if not v.get('count') or (name.startswith('unit-') and v.get('skips')):raise ValueError(name)
        check(len(v['ids']),v['count'],'observed test names')
        check(len(v['skipped']),v['skips'],'recorded skip reasons')
        if name.startswith('unit-') and not all(t.startswith('correction.test_'+name[5:]+'.') for t in v['ids']):
            raise ValueError('test names')
        for k,h in v.get('tests',{}).items():
            check(checksum(EXTRAS/(k.replace('.','/')+'.py')),h,'tested code')
    return sha

def evaluate(b,cfg,build):
    passed={};pending=[]
    for name,items in GATES.items():
        results={k:verify_gate(b,k,cfg) for k in items}
        if all(results.values()):passed[name]=results
        else:pending.extend(k for k,v in results.items() if not v)
    primary={k:passed[k] for k in list(GATES)[:7] if k in passed}
    science=digest([build,primary]) if len(primary)==7 else None
    delivery=digest([build,passed]) if len(passed)==len(GATES) else None
    # Every permission has durable, reproducible provenance before SQL can expose a task.
    if science:atomic(HOME/'science.json',dict(build=build,results=primary,permit=science))
    if delivery:atomic(HOME/'delivery.json',dict(build=build,results=passed,permit=delivery))
    admission.grant(b,build,science,delivery)
    return dict(passed=list(passed),pending=pending,science=science,delivery=delivery)

def check_access(delivery=False):
    build_info()
    b=Board()
    try:
        for k in (['science','delivery'] if delivery else ['science']):
            doc=read(HOME/(k+'.json'))
            build=checksum(ACTIVE)
            check(build,doc['build'],'pinned gate')
            check(set(doc['results']),set(GATES if k=='delivery' else list(GATES)[:7]),'gate coverage')
            code=digest([build,doc['results']])
            check(code,doc['permit'],'signed-off checks')
            check(tuple(b.db.execute(f'SELECT build,{k} FROM r41_arm,r41_permit').fetchone()),(build,code),'admission')
    finally:b.db.close()

def tick():
    b=Board()
    current=None
    state=dict(at=time.time(),matrix=None,science=None,delivery=None)
    try:
        try:state['matrix']=admission.sync_matrix(b)
        except Exception as e:state['matrix_error']=str(e)[:300]
        try:admission.sync_cost(b)
        except Exception as e:state['cost_error']=str(e)[:300]
        current=b.db.execute('SELECT build FROM r41_arm').fetchone()[0]
        if current:
            check(checksum(ACTIVE),current,'active build')
            config=build_info()
            state.update(evaluate(b,config,current))
            if state['delivery']:
                allow=HOME/'publication-intent.json'
                done=receipt(b,'review/package')
                if done and allow.exists():
                    intent=read(allow)
                    check(intent['build'],current,'delivery revision')
                    proof=checksum(OUT/'reports/verification.json')
                    check(done[0]['verified'],proof,'verified release')
                    check_access(True)
                    atomic(LOCAL/'release-authority.json',dict(**intent,proof=proof))
        else:state['disarmed']=True
    except Exception as e:
        # Invalid evidence cannot be a transient grant. Keep compatible work going.
        if current and isinstance(e,(OSError,TimeoutError)):
            admission.grant(b,current,None,None)
        else:admission.arm(b)
        state['failure']=str(e)[:500]
    finally:
        names=['wait-science','wait-delivery','wait-matrix','wait-slot','wait-cost','wait-access']
        state['waiting']={k:b.db.execute("SELECT count(*) FROM task WHERE status=?",(k,)).fetchone()[0] for k in names}
        atomic(HOME/'status41.json',state)
        b.db.close()
    return state
