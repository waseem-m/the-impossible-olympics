"""Unattended, dependency-driven handoff after Critic Capacity II closes its ledger."""
import os
import sys
import time
import traceback
from unittest.mock import patch

from critic_study import core, learning
from finish_line import data, pool
from tier1.common import read, save, sha, stamp
from . import confirmation
from .design import (II, LOCAL, NEW, ALL, GRID, END, LABEL, PANELS, depth, register, root,
                     attach, record, verify_age)
from .dispatch import Batch, Gate, Task, LIMIT


def status(stage,**details):
    save(LOCAL/'status.json',dict(stage=stage,at=stamp(),**details),replace=True)
    print(stamp(),stage,details,flush=True)


def ready(g):
    return (II/'complete.json').is_file() and g.finished.exists() and not (g.root/'depth-owner.json').exists()


def preflight(out,run):
    p,w,s=run
    # Separate process and scratch root per seed. Reuse the original two-update parity proof.
    with patch.object(learning,'SEEDS',(s,)):
        learning.preflight(out/'checks'/str(s),p,w)


def score(out,run,age,t,n):
    data.evaluate(out,t,n,LABEL(run,age),record(out,run,age))


def publish(out,age,final=False):
    # Report failures have no effect on admission, selection or test access.
    marker=out/'publication'/('final.json' if final else f'{age}.json')
    try:
        from .report import render
        render(out,age,final)
    except Exception:
        save(LOCAL/'report-error.json',dict(at=stamp(),age=age,trace=traceback.format_exc()),replace=True)
        traceback.print_exc()
        if final:
            raise
        save(marker,dict(at=stamp(),published=False))
    else:
        save(marker,dict(at=stamp(),published=True))


def advance(out,age):
    pool.tick()
    proof=verify_age(out,age,NEW)
    proof.update(read(out/'archive'/f'{age}.json'))
    assert len(proof)==len(ALL)
    data.freeze(out/'rungs'/f'{age}.json',proof)


def training_graph(out):
    # Each cost marker admits the next age immediately, independently of scoring.
    # Every score/probe reads an immutable age-specific snapshot.
    issued=set()
    def refresh(queue):
        for run in NEW:
            path=depth.path(out,run)
            for age in GRID:
                key=run,age
                cost=path/f'cost-{age}.json'
                if cost not in queue.jobs:
                    queue.add(Task(cost,learning.train,(out,*run,age),'training',age))
                if cost not in queue.done:
                    break
                if key in issued:
                    continue
                i=LABEL(run,age)
                for t in reversed(PANELS):
                    for n in (2,1):
                        queue.add(Task(data.receipt(out,t,n,i),score,(out,run,age,t,n),t))
                probe=out/'diagnostics'/f'{i}.json'
                queue.add(Task(probe,learning.probe,(path,age,probe),'probe'))
                issued.add(key)
        for age in GRID:
            marker=out/'rungs'/f'{age}.json'
            if marker not in queue.jobs:
                for run in NEW:
                    i=LABEL(run,age)
                    needs=[out/'diagnostics'/f'{i}.json']+[data.receipt(out,t,n,i)
                                                        for t in PANELS for n in (1,2)]
                    if (run,age) not in issued or not all(x in queue.done for x in needs):
                        return
                queue.add(Task(marker,advance,(out,age),'verify'))
            if marker not in queue.done:
                break
            report=out/'publication'/f'{age}.json'
            queue.add(Task(report,publish,(out,age),'report'))
            if report not in queue.done and report not in queue.failed:
                break
    return refresh


def execute(out,g):
    def batch(name,initial,refresh=None,deadline=core.CLOSE):
        status(name)
        return Batch(out,g,name).run(initial,refresh,deadline)
    if not (out/'confirmation-lock.json').exists():
        if any((out/'races').glob('fresh*')):
            raise RuntimeError('Orphan confirmation data')
        checks=[Task(out/'checks'/str(s)/'preflight'/f'{p}-{w}'/'pass.json',
                     preflight,(out,(p,w,s)),'preflight') for p,w,s in NEW]
        checks.append(Task(out/'extension.json',attach,(out,),'archive'))
        if not batch('preflight',checks,deadline=core.TRAIN_STOP):
            return False
        data.freeze(out/'parity.json',{str(j.marker.relative_to(out)):sha(j.marker) for j in checks})
        success=batch('training',[],training_graph(out),core.TRAIN_STOP)
        if not success and not all((out/'rungs'/f'{a}.json').exists() for a in GRID):
            return False
    status('sealing')
    g.claim(1)
    seal=confirmation.lock(out)
    jobs=[Task(data.receipt(out,t,n,i),confirmation.fresh,(out,t,n,i,r),'confirmation')
          for n in (2,1) for t in core.STAGES for i,r in seal['records'].items()]
    if not batch('confirmation',jobs):
        return False
    status('analysis')
    g.claim(1)
    confirmation.assess(out,seal)
    if not batch('publication',[Task(out/'publication/final.json',publish,(out,END,True),'report')]):
        return False
    assert read(out/'publication/final.json')['published']
    files=['protocol','parity','extension','selection','confirmation-lock','confirmed-receipts',
           'verdict','interactions','publication/final']
    save(out/'complete.json',dict(at=stamp(),hashes={k:sha(out/f'{k}.json') for k in files},
         rungs={str(a):sha(out/'rungs'/f'{a}.json') for a in GRID}))
    return True


def main():
    assert LIMIT==21 and os.environ['OLYMPICS_RESERVE_GIB']=='20'
    g=Gate()
    if sys.argv[1:]==['release']:
        g.release(post_stop=True)
        return
    LOCAL.mkdir(exist_ok=True)
    out=root()
    if (out/'complete.json').is_file():
        return
    register(out)
    if sys.argv[1:]==['register']:
        return
    assert not sys.argv[1:]
    cutoff=core.CLOSE if (out/'confirmation-lock.json').exists() else core.TRAIN_STOP
    status('queued',dependency='Critic II completion and lease release',protocol=sha(out/'protocol.json'))
    while time.time()<cutoff:
        pool.tick()
        if ready(g) and pool.safe(out,LIMIT):
            break
        time.sleep(15)
    else:
        status('closed before admission')
        return
    g.begin()
    try:
        ok=execute(out,g)
        status('complete' if ok else 'incomplete, check errors and operational window')
    finally:
        g.release()


if __name__=='__main__':
    main()
