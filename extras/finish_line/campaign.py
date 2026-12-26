"""Resumable final campaign. The confirmation lock is the last selection boundary."""
from datetime import datetime
from itertools import chain
import time
import traceback
import unittest

from fixed_race.study import token,CLOSE
from hpo.design import TZ,PACKAGE
from tier1.common import save, read, sha, stamp, versions
from .data import (root,LOCAL,FX,revision,inventory,reusable,identity,SEEDS,MID,panel,DIAG,
                   CORE,VERSION,receipt)
from .pool import Dispatch,tick
from .practice import preflight
from .research import investigate
from .selection import stats,nominees,shortlist
from .confirm import confirm
from . import demo

CUT=datetime(2026,12,28,3,tzinfo=TZ).timestamp()


def register(out):
    path=out/'protocol.json'
    if not path.exists():
        save(path,dict(at=stamp(),revision=revision(),versions=versions(),adapter=VERSION,
             screen=sha(out/'screen.json'),prior='d37b504',seeds=SEEDS,
             baseline='Fast',principal='validation-selected challenger vs Living, ordinary, both distances',
             rules='97.5% paired intervals, 20 joint finishes, .05 completion and .03 speed margins',
             hard='flag loss >=.10 or upper interval below -.05',nominal='no loss >.05',
             nomination='ordinary, hard, speed, frontier, near-ties and neighbors per family',
             decision='Prespecification in finish_line.research and finish_line.selection at revision',
             confirmation={s:[v['key'] for v in panel(s,1)] for s in ('test0','test1','test2')},
             rescue='A vs B if two inconclusive diagnostic blocks',
             speed=[.10,.25,.5],kl=[0.,.125,.5],gae=[.995,.999],gamma=1.,
             goals=[MID*2**i for i in range(4)],package=PACKAGE,selection_cut=CUT,
             confirm_by=CLOSE,training_stop=CLOSE-7200))
    return read(path)


def reconcile(out,roster,stamp_name):
    path=out/f'{stamp_name}.json'
    if not path.exists():
        current,_=inventory()
        # Include all former finalists as benchmarks without touching their scores.
        prior=FX/'fixed-distance-v2'
        base=read(prior/'registration.json')['roster']
        for f in (prior/'primary/independent/biped-hurdles').glob('*.json'):
            record=base[f.stem]
            current.setdefault(identity(record)[:20],record)
        seen={identity(r) for r in roster.values()}
        added={}
        for i,r in current.items():
            if identity(r) not in seen:
                assert i not in roster
                added[i]=r
                seen.add(identity(r))
        save(path,dict(at=stamp(),records=added))
    extra=read(path)['records']
    roster.update(extra)
    return sorted(extra)


def process(out,d):
    if (out/'shortlist.json').exists():
        seal=read(out/'shortlist.json')
        confirm(out,d,seal['records'],seal['selection'])
        return
    roster=read(out/'screen.json')['records']
    assert read(out/'examples.json')['Ramp']==[14,1]
    if not (out/'practice-check.json').exists():
        if not d.batch('resumption proof',[(out/'practice-check.json',preflight,(out,roster))]):
            raise RuntimeError('Practice preflight failed')
    assert read(out/'practice-check.json')['exact']==['mixed','extreme-KL']
    # Run the first matched pilot alongside missing evaluations, without
    # using these later entrants to retroactively alter primary routing.
    try:
        demo.produce(out,d,roster)
    except Exception:
        save(out/'replay-error.json',dict(at=stamp(),trace=traceback.format_exc()),replace=True)
    base=stats(out,'dev',roster)
    tick()
    selected=nominees(out,roster,base)
    more=reconcile(out,roster,'intake')
    lookup=reusable()
    extras=list(chain(d.races('dev',roster,more,lookup),d.races('validation',roster,selected,lookup)))
    methods=investigate(d,roster,base,CUT,extras)
    if not (out/'training-lock.json').exists():
        save(out/'training-lock.json',dict(at=stamp(),methods=methods,
             ids=sorted(i for i,k in roster.items() if k.get('experiment'))))
    lock=read(out/'training-lock.json')
    assert methods==lock['methods']
    reconcile(out,roster,'final-intake')
    d.batch('refresh development',d.races('dev',roster,sorted(roster),lookup))
    table=stats(out,'dev',roster)
    tick()
    # Every measured student age stays eligible for validation.
    validation=sorted(set(nominees(out,roster,table))|set(lock['ids'])|set(selected))
    d.batch('selection validation',d.races('validation',roster,validation,lookup))
    val=stats(out,'validation',validation)
    if not set((*CORE,*methods,'Mix1','Mix2','Mix3')).issubset(val):
        raise RuntimeError('Missing mandatory validation receipts')
    frozen=shortlist(out,roster,val,methods)
    save(out/'shortlist.json',dict(at=stamp(),selection=frozen,records=roster,
         development=len(table),validation=len(val),missing=sorted(set(validation)-val.keys())))
    confirm(out,d,roster,frozen)


def main():
    out=root()
    if time.time()>=CLOSE or (out/'complete.json').exists():
        return
    register(out)
    while not (out/'screen-done.json').is_file():
        tick()
        if time.time()>=CLOSE:
            return
        time.sleep(30)
    while not (LOCAL.parent/'rl-distill-hpo-local/capacity/sd-finished').exists():
        tick()
        time.sleep(5)
    if not (out/'tests.json').exists():
        tests=unittest.defaultTestLoader.loadTestsFromNames(['finish_line.test_final','finish_line.test_decisions'])
        if not unittest.TextTestRunner().run(tests).wasSuccessful():
            raise RuntimeError('Release checks failed')
        save(out/'tests.json',dict(count=tests.countTestCases(),at=stamp()))
    with Dispatch(out) as d:
        process(out,d)
        tick()
        # These matched probes cannot change selection or the official panel.
        try:
            seal=read(out/'shortlist.json')
            check=sorted(set(['Mix2',seal['selection']['primary'],*seal['selection']['methods']]))
            pending=chain.from_iterable(d.races(f'gap0-{j}',seal['records'],check) for j in range(24))
            d.batch('post-lock spacing response',pending)
            save(out/'diagnostic-extension.json',dict(athletes=check),replace=True)
        except Exception:
            save(out/'probe-error.json',dict(at=stamp(),trace=traceback.format_exc()),replace=True)
        if not (out/'verdict.json').exists():
            raise RuntimeError('Missing independent results')
        try:
            from .spring import secondary
            secondary(out,d)
        except Exception:
            save(out/'secondary-error.json',dict(at=stamp(),trace=traceback.format_exc()),replace=True)
            print(traceback.format_exc(),flush=True)
    save(out/'complete.json',dict(at=stamp(),verdict=sha(out/'verdict.json')))


if __name__=='__main__':
    main()
