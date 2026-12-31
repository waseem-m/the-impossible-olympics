"""Verification tasks run only as scheduler-accounted, isolated jobs."""
from .ledger import Board,atomic
from .provenance import EXTRAS,LOCAL,checksum,writer,semantics
from .inventory import read
import os,sys,time
def execute_check(name):
    from .release import gate,tested
    from .guard import HOME,verify_launch
    from .provenance import check
    launch=os.environ['R41_LAUNCH']
    snapshot=HOME/'builds'/(launch+'.json')
    check(checksum(snapshot),launch,'immutable launch')
    cfg=read(snapshot)
    check(cfg['path'],str(EXTRAS),'test checkout')
    check(cfg['head'],os.environ['R41_HEAD'],'checkout identity')
    for f,h in cfg['files'].items():check(checksum(EXTRAS/f),h,'start '+f)
    if name.startswith('unit-'):
        import unittest
        case=unittest.defaultTestLoader.loadTestsFromName('correction.test_'+name[5:])
        outcome=tested(case)
    elif name.startswith('chain-'):
        from .chain import exercise
        route=name[6:]
        if 'proof/'+name in cfg['tasks']:
            from .guard import receipt
            from .ledger import Board
            board=Board()
            try: prior=receipt(board,'audit41/proof/'+name)
            finally: board.db.close()
            if not prior:raise ValueError('unfinished chain '+name)
            outcome=exercise(route,verify_only=True)
            if outcome is not None:
                check(outcome,prior[0]['result'],'unchanged completed chain')
        else:outcome=exercise(route)
    else:outcome=gate(name)
    if outcome is None:return None
    files=cfg['files']
    used=set()
    for mod in list(sys.modules.values()):
        path=getattr(mod,'__file__',None)
        if not path:continue
        p=__import__('pathlib').Path(path)
        if p.is_relative_to(EXTRAS) and p.suffix=='.py':
            key=str(p.relative_to(EXTRAS))
            if key in files:used.add(key)
    if name.startswith('chain-') or name in ('unit-player41','unit-delivery','unit-closeout','defects'):
        used.update(k for k in files if k.startswith('population/web/') or k.endswith('.html'))
    used.update(['correction/go','correction/router.py','run','correction/compatibility.json'])
    for f in sorted(used):check(checksum(EXTRAS/f),files[f],'end '+f)
    answer=dict(name=name,writer=writer(),semantics=semantics(),result=outcome,
                launch=launch,head=cfg['head'],dependencies=sorted(used))
    verify_launch(answer,cfg,HOME)
    return answer

def enqueue(tag,names):
    b=Board()
    with b.transaction():
        active=[v[0] for v in b.db.execute("SELECT id FROM task WHERE kind='audit41' AND status IN ('active','ready') ORDER BY rowid")]
        for name in names:
            i='audit41/'+tag+'/'+name
            dep=active[-2:-1] if len(active)>=2 else []
            b.add(i,'audit41',1,dict(name=name),dep)
            active.append(i)
if __name__=='__main__':enqueue(sys.argv[1],sys.argv[2:])
