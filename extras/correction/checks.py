"""Verification tasks run only as scheduler-accounted, isolated jobs."""
from .ledger import Board,atomic
from .provenance import EXTRAS,LOCAL,checksum,writer,semantics
from .inventory import read
import os,sys,time
def execute_check(name):
    from .release import gate
    if name.startswith('unit-'):
        import unittest
        case=unittest.defaultTestLoader.loadTestsFromName('correction.test_'+name[5:])
        r=unittest.TextTestRunner(verbosity=2).run(case)
        if not r.wasSuccessful() or not r.testsRun:raise RuntimeError(name)
        outcome=dict(count=r.testsRun,skips=len(r.skipped))
    elif name.startswith('chain-'):
        from .chain import exercise
        outcome=exercise(name[6:])
    else:outcome=gate(name)
    if outcome is None:return None
    return dict(name=name,writer=writer(),semantics=semantics(),result=outcome)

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
