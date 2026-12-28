"""Release gates run inside accounted slots. Tests cannot start a production career."""
import hashlib,importlib,unittest,os,time,json
from pathlib import Path
from .provenance import EXTRAS, LOCAL, checksum, digest, semantics
from .ledger import atomic, Board

GROUPS={
 'physics':['academy','clinic','athlete_audit','tier1','overnight','refinement','sprint80'],
 'races':['fixed_race','finish_line','hpo','arena_runtime'],
 'critics':['critic_study','critic_depth','critic_matrix','population'],
 'defects':['correction'],
 'integration':['correction'], 'delivery':['correction']
}

def suite(name):
    return [d+'.'+p.stem for d in GROUPS[name] for p in sorted((EXTRAS/d).glob('test*.py'))]

def tested(test):
    def names(suite):
        if isinstance(suite,unittest.TestSuite):
            for item in suite:yield from names(item)
        else:yield suite.id()
    ids=list(names(test))
    result=unittest.TextTestRunner(verbosity=2).run(test)
    if not result.wasSuccessful() or not ids or len(ids)!=result.testsRun:
        raise RuntimeError('regression failure')
    return dict(count=result.testsRun,skips=len(result.skipped),ids=ids,
                skipped=[(case.id(),why) for case,why in result.skipped])

def gate(name):
    if name=='ancestry':
        from correction.probe import probe
        return probe()
    if name=='pilot':
        from correction.pilot import pilot
        return pilot()
    mods=suite(name)
    test=unittest.defaultTestLoader.loadTestsFromNames(mods)
    return dict(name=name,modules=mods,**tested(test),semantics=semantics(),
                tests={n:checksum(EXTRAS/(n.replace('.','/')+'.py')) for n in mods})
