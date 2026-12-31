"""One lease, one immutable registration, continuation before selection before confirmation."""
import sys
import time
import traceback

from finish_line import data, pool
from finish_line.lease import Lease, LIMIT
from tier1.common import read, save, sha, stamp
from critic_study import core
from . import confirmation, training
from .design import ADDED, START, PRIOR, LOCAL, RUNS, root, register, import_history, label


def gate():
    g=Lease()
    g.lease=g.root/'depth-owner.json'
    return g


def status(stage, **extra):
    save(LOCAL/'status.json',dict(at=stamp(),stage=stage,**extra),replace=True)
    print(stamp(),stage,flush=True)


def require(ok,stage):
    if not ok:
        raise RuntimeError(f'Incomplete {stage}. Check quarantines and operational deadline.')


def publish(out,d):
    d.reserve(1)
    try:
        from .report import render
        render(out)
    except Exception:
        save(LOCAL/'report-error.json',dict(at=stamp(),trace=traceback.format_exc()),replace=True)
        traceback.print_exc()
    finally:
        d.reserve(0)
        pool.tick()


def execute(out,d):
    if not (out/'confirmation-lock.json').exists():
        if any((out/'races').glob('fresh*')):
            raise RuntimeError('Cannot reselect with orphan fresh evidence')
        status('checking continuation parity',careers=len(RUNS),protocol=sha(out/'protocol.json'))
        import_history(out)
        checks=[(out/'preflight'/label(r,START)/'pass.json',training.preflight,(out,r)) for r in RUNS]
        require(d.batch('exact recovery',checks,core.TRAIN_STOP),'recovery')
        data.freeze(out/'parity.json',{str(p.relative_to(out)):sha(p) for p,_,_ in checks})
        for age in ADDED:
            if (out/'rungs'/f'{age}.json').exists():
                continue
            status('training and paired evaluations',age=age)
            jobs,after=training.work(out,age)
            require(d.batch(f'{age} PPO and evaluation',jobs,core.TRAIN_STOP,after=after),str(age))
            training.verify_rung(out,age)
            publish(out,d)
    d.reserve(1)
    seal=confirmation.lock(out)
    status('fresh confirmation',athletes=len(seal['records']),lock=sha(out/'confirmation-lock.json'))
    work=((data.receipt(out,t,n,i),confirmation.fresh,(out,t,n,i,r))
          for i,r in seal['records'].items() for t in core.STAGES for n in (2,1))
    require(d.batch('fresh matched races',work),'confirmation')
    d.reserve(1)
    status('paired analysis')
    confirmation.assess(out,seal)
    publish(out,d)


def main():
    g=gate()
    if sys.argv[1:]==['release']:
        g.release(post_stop=True)
        return
    LOCAL.mkdir(exist_ok=True)
    out=root()
    if (out/'complete.json').exists():
        return
    resume_test=(out/'confirmation-lock.json').exists()
    cutoff=core.CLOSE if resume_test else core.TRAIN_STOP
    while time.time()<cutoff:
        pool.tick()
        if g.finished.exists() and pool.safe(out,LIMIT):
            break
        time.sleep(20)
    else:
        status('operational window closed')
        return
    register(out)
    dispatch=pool.Dispatch(out,LOCAL)
    dispatch.gate=g
    with dispatch as d:
        execute(out,d)
    assert sha(PRIOR/'verdict.json')==read(PRIOR/'complete.json')['verdict']
    save(out/'complete.json',dict(at=stamp(),verdict=sha(out/'verdict.json'),
         interactions=sha(out/'interactions.json'),protocol=sha(out/'protocol.json')))
    status('finished',manifest=sha(out/'complete.json'))


if __name__=='__main__':
    main()
