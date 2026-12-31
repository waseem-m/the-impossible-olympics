"""Reduced, isolated four-study integration. Real PPO, MuJoCo, locks and files.

The only reductions are the age grid, diagnostic episodes, panel size and the
released archive subset. No production test key or precomputed score is read.
Run through correction.checks with an accounted slot. The two branches exercise
both decisions independently of the optimizer's success in two short updates.
"""
import os,json,sys,time
from contextlib import ExitStack
from itertools import product
from pathlib import Path
from unittest.mock import patch
from . import contracts as c, studies as s, graph, evidence, baselines, presentation, qualification
from .inventory import read, F
from .provenance import LOCAL, OUT, check, checksum, digest
from .ledger import Board,atomic,keyfile
from finish_line import data,practice
from critic_study import core, learning, confirm
from critic_depth import confirmation as depth
from critic_matrix import confirmation as matrix

def exercise(route,verify_only=False):
    if route not in ('positive','negative'):raise ValueError(route)
    chosen=['Fast',128] if route=='positive' else []
    root=LOCAL/'r41'/('pipeline-'+route)
    if verify_only:
        import sqlite3
        from types import SimpleNamespace
        b=SimpleNamespace(db=sqlite3.connect((root/'work.sqlite').as_uri()+'?mode=ro',uri=True))
    else:
        root.mkdir(parents=True,exist_ok=True)
        b=Board(root)
    book=read(OUT/'lineage.json')
    start=practice.STRIDE
    end=2*start
    tiny=dict(START=start,END=end,FIRST=(start,),ADDED=(end,),GRID=(start,end),
              MIX_B=c.MIX_B.rsplit('-',1)[0]+'-'+str(start))
    base=271000000+(500000 if chosen else 0)
    def panel(t,n):
        if t not in ('dev','validation'):raise ValueError(t)
        low=base+(100 if t=='validation' else 0)
        types=['nominal']+['ordinary']*(1 if t=='dev' else 8)+['hard']
        return [dict(key=low+j,tier=v,repeats=n) for j,v in enumerate(types)]
    def keys(stage,block):
        a=base+10000*(c.STUDIES.index(stage)+1)+block*100
        return list(range(a,a+len(panel('validation',1))))
    def anchors(stage,ids,info,put):
        # Test-only references already supplied in the diagnostic archive.
        return {i:[i] for i in ('Living','Geometry','Wide') if i in ids}
    saved=read(F/'shortlist.json')['records']
    old=qualification.archive_roles(saved)
    def pause():
        s.beat()
        return Path(os.environ['V2_PAUSE']).exists()
    with ExitStack() as stack:
        def put(module,k,v):stack.enter_context(patch.object(module,k,v))
        for lib in (c,s,graph):
            for k,v in tiny.items():
                if hasattr(lib,k):put(lib,k,v)
        put(s,'OUT',root);put(s,'ROOT',root/'common')
        put(s,'Board',lambda:b);put(presentation,'REPORT',root/'reports')
        receipt=data.receipt
        def isolated(out,*args):
            if not out.is_relative_to(root):raise ValueError('outside diagnostic root '+str(out))
            return receipt(out,*args)
        put(data,'receipt',isolated)
        put(c,'race_keys',keys);put(data,'panel',panel)
        put(confirm,'BLOCK_SIZE',len(panel('validation',1)))
        put(depth,'START',start);put(depth,'END',end)
        put(matrix,'HALF',start);put(matrix,'END',end)
        put(baselines,'comparators',anchors)
        put(learning,'PROBE_COUNT',1)
        protocol=dict(test_only=True,route=route,keys=base,grid=list(c.GRID))
        if verify_only:check(read(root/'protocol.json'),protocol,'diagnostic protocol')
        else:data.freeze(root/'protocol.json',protocol)
        controls=sorted(set(qualification.EXPECTED)|{'Fast','Living','Living2','Wide','Mix1','Mix2','Mix3'})
        for i in controls:
            r=saved[i]
            if i in old:r=qualification.bind(i,r,old[i],saved,saved[old[i]])
            if verify_only:check(s.info(i),r,'diagnostic control')
            else:s.put(i,r)
        # On a new writer, re-attest immutable inputs before any additional race.
        # Never issue a second trajectory or replace an existing signed decision.
        for stage in c.STUDIES:
            directory=s.work(stage)
            if not (directory/'confirmation-lock.json').exists():break
            lock=s.seal(stage)
            if (directory/'complete.json').exists():
                c.validate_previous(stage,lock,read(directory/'complete.json'))
        def summary():
            checks={}
            for stage in c.STUDIES:
                out=s.work(stage)
                proof=read(out/'complete.json')
                lock=s.sealed(stage)
                c.validate_previous(stage,lock,proof)
                checks[stage]=checksum(out/'complete.json')
                if stage=='Final':
                    v=read(out/'verdict.json')
                    for i,p in qualification.EXPECTED.items():check(v['claims'][i]['parent'],p,'archive to verdict')
                    if not any(d['ordinary']['joint']>=20 for row in v['pairs'].values() for pair in row.values() for d in pair.values()):
                        raise ValueError('no supported pace')
            count=b.db.execute("select count(*) from task where status='done' and kind='fit'").fetchone()[0]
            check(count,69,'42 first ages plus 27 continuations')
            check(b.db.execute("select count(*) from task where status='done' and kind='fit' and json_extract(params,'$.owner')='I-depth'").fetchone()[0],
                  6 if chosen else 0,'extension ownership')
            b.db.close()
            return dict(route=route,verified=checks,decisions=count*start,interrupted=read(root/'interrupted.json')['task'])
        if verify_only:
            if b.db.execute("select 1 from task where kind!='branch-start' and status!='done'").fetchone():
                raise ValueError('incomplete diagnostic ledger')
            for task,sha in b.db.execute("select id,receipt from task where status='done'"):
                check(checksum(keyfile(root/'receipts',task,'.json')),sha,'diagnostic receipt '+task)
            return summary()
        b.reconcile()
        # Internal tasks are single-process and are never admitted into production.
        for row in b.db.execute("select token from task where status='active'").fetchall():
            b.end(row[0],'yield')
        def finish(task,token,v):
            f=keyfile(root/'receipts',task,'.json')
            atomic(f,dict(task=task,token=token,result=v))
            b.end(token,'done',checksum(f))
        b.add('parents','parents',1,{})
        if t:=b.claim('parents'):
            for i in controls:
                if pause():
                    b.end(t,'yield');return
                s.panels(i,('dev','validation'))
            finish('parents',t,{i:data.identity(s.info(i)) for i in controls})
        with b.transaction():
            graph.register_grid(b,'Final')
            kids=[graph.age_id(g,seed,start) for g,seed in product(c.ORIGINAL,c.SEEDS)]
            b.add('seal/Final','seal',3,dict(stage='Final'),['measure/'+i for i in kids])
        data.freeze(s.ROOT/'validation.json',sorted(controls+kids))
        while True:
            if pause():return
            todo=[v for v in b.eligible(4096,now=1) if v['kind']!='branch-start']
            if not todo:break
            r=todo[0];q=json.loads(r['params']);task=r['id'];kind=r['kind']
            token=b.claim(task)
            if not token:raise ValueError(task)
            b.bind(token,os.getpid())
            if kind=='depth':
                # A genuine branch registration with a deterministic test input,
                # including the case the short pilot does not yield naturally.
                data.freeze(s.ROOT/'extension.json',dict(source='dev-fixture',extend=chosen))
                with b.transaction():graph.admit_depth(b,chosen)
                result=dict(extend=chosen)
            elif kind=='publish':
                result=presentation.summary(q['stage'])
            else:
                result=s.run(task,kind,book,q,Path(os.environ['V2_PAUSE']))
            if result is None:
                b.end(token,'yield');return
            if kind=='confirm' and not (root/'interrupted.json').exists():
                lock=s.work(q['stage'])/'confirmation-lock.json'
                atomic(root/'interrupted.json',dict(sha=checksum(lock),task=task,receipts=result))
                b.end(token,'yield')
                b.db.close()
                b=Board(root)
                check(s.seal(q['stage']),read(lock),'confirmation restart')
                continue
            if kind=='confirm':
                cut=read(root/'interrupted.json')
                if task==cut['task']:
                    check(checksum(s.work(q['stage'])/'confirmation-lock.json'),cut['sha'],'unchanged selection')
                    check(json.loads(json.dumps(result)),cut['receipts'],'no repeated simulation')
            finish(task,token,result)
        return summary()
