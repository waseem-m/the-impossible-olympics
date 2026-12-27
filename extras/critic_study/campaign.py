"""Run once or resume. All training paths finish before the one-way confirmation lock."""
import sys
import time
import traceback

from finish_line import data
from finish_line.lease import Lease
from finish_line.pool import Dispatch, tick, safe
from tier1.common import read, save, sha, stamp
from . import confirm, learning, route
from .core import (AGES, END, BLOCKS, SEEDS, OLD, LOCAL, STAGES, TRAIN_STOP, CLOSE,
                   folder, jobs_for, label, old_id, previous, register, root, source_for,
                   evaluate, verify_checkpoint, verify_rows)


def handoff():
    done = OLD/'complete.json'
    if not done.exists():
        return 'waiting for final confirmation, spacing and Spring'
    if not (OLD/'verdict.json').exists() or sha(OLD/'verdict.json') != read(done)['verdict']:
        return 'waiting for verified predecessor completion'
    gate = OLD/'spring/gate.json'
    if not gate.exists() or (read(gate)['admit'] and not (OLD/'spring/exploratory.json').exists()):
        return 'waiting for Spring resolution'
    if not Lease().finished.exists():
        return 'waiting for previous owner release'
    return None


def status(text, **extra):
    save(LOCAL/'status.json',dict(at=stamp(),status=text,**extra),replace=True)
    print(stamp(),text,flush=True)


def report(out, d):
    # Reporting errors must not terminate training or open a second investigation.
    d.reserve(1)
    try:
        from .report import render
        render(out)
    except Exception:
        save(LOCAL/'report-error.json',dict(at=stamp(),trace=traceback.format_exc()),replace=True)
        traceback.print_exc()
    finally:
        d.reserve(0)
        tick()


def batch(d, name, jobs, deadline=CLOSE):
    if time.time()>=deadline:
        raise TimeoutError(name)
    if not d.batch(name, jobs, deadline):
        raise RuntimeError(f'No inference or promotion on incomplete block {name}')
    tick()


def run_age(out, d, age, runs, roster):
    specs = [(p,w,s,age) for p,w,s in runs]
    jobs = [(folder(out,*cfg)/f'cost-{age}.json',learning.train,(out,*cfg))
            for cfg in specs if cfg[1]!=64 or age>END]
    batch(d,f'PPO {age}',jobs,TRAIN_STOP)
    imported = {}
    probe_jobs = []
    for cfg in specs:
        p,w,s,_ = cfg
        i = label(*cfg)
        path = folder(out,*cfg)
        control = w==64 and age<=END
        evidence = verify_checkpoint(path,age)
        if control:
            assert evidence == read(out/'protocol.json')['archive'][f'{p}-{s}']['checkpoints'][str(age)]
            imported[i] = old_id(p,s,age)
        else:
            assert read(path/'init.json') == read(previous(p,s)/'init.json')
        r = data.snapshot(path/f'policy-{age}.json',f'{p}-w{w}-{s}')
        roster[i] = dict(r,base_id=p,critic=w,arm=BLOCKS[p][0])
        target = out/'diagnostics'/f'{i}.json'
        probe_jobs.append((target,learning.probe,(path,age,target)))
    checks = []
    for cfg in specs:
        i = label(*cfg)
        for stage in ('dev','validation'):
            for n in (1,2):
                source = source_for(imported[i],roster[i],stage,n) if i in imported else None
                checks.append((data.receipt(out,stage,n,i),evaluate,
                               (out,stage,n,i,roster[i],source)))
    batch(d,f'paired development {age}',checks)
    batch(d,f'value calibration {age}',probe_jobs)
    evidence = {}
    for path, _, (_,stage,n,i,r,_) in checks:
        verify_rows(out,stage,n,i,r)
        evidence[str(path.relative_to(out))] = sha(path)
    for path, _, _ in probe_jobs:
        evidence[str(path.relative_to(out))] = sha(path)
    data.freeze(out/'rungs'/f'{age}.json',evidence)
    report(out,d)


def schedule(out,d):
    # On restart a locked study cannot return to selection, even after partial scoring.
    if (out/'confirmation-lock.json').exists():
        seal = confirm.lock(out,{}, {})
    else:
        if any((out/'races').glob('fresh*')):
            raise RuntimeError('Orphan confirmation. No new selection permitted.')
        pre = [(out/'preflight'/f'{p}-{w}'/'pass.json',learning.preflight,(out,p,w))
               for p,(_,ws) in BLOCKS.items() for w in ws]
        batch(d,'actor, optimizer and exact restore proofs',pre,TRAIN_STOP)
        roster = {p:read(previous(p,SEEDS[0])/'job.json')['parent'] for p in BLOCKS}
        checks = [(data.receipt(out,t,n,p),evaluate,(out,t,n,p,r,source_for(p,r,t,n)))
                  for p,r in roster.items() for t in ('dev','validation') for n in (1,2)]
        batch(d,'frozen parent references',checks)
        for _,_,(_,t,n,p,r,_) in checks:
            verify_rows(out,t,n,p,r)
        baseline = [x for p in BLOCKS for x in jobs_for(p)]
        for age in AGES:
            run_age(out,d,age,baseline,roster)
        decision = route.extension(out)
        if decision['extend']:
            p,w = decision['extend']
            runs = [(p,v,s) for v in (64,w) for s in SEEDS]
            run_age(out,d,2*END,runs,roster)
        choices = route.select(out,roster,decision)
        seal = confirm.lock(out,roster,choices)
    status('sealed for independent confirmation',athletes=len(seal['records']))
    fresh = ((data.receipt(out,t,n,i),evaluate,(out,t,n,i,r))
             for i,r in seal['records'].items() for t in STAGES for n in (1,2))
    batch(d,'fresh confirmation',fresh)
    d.reserve(1)
    confirm.assess(out,seal)
    report(out,d)


def gate():
    lease = Lease()
    lease.lease = lease.root/'critic-owner.json'
    return lease


def main():
    if sys.argv[1:] == ['release']:
        gate().release(post_stop=True)
        return
    LOCAL.mkdir(exist_ok=True)
    out = root()
    if (out/'complete.json').exists():
        return
    register(out)
    if not (LOCAL/'LATEST.md').exists():
        from .report import write
        write('LATEST.md', '# Critic capacity · queued\n\nThe nine archived control careers passed integrity checks. '
              'See status.json for the handoff and active.json for admitted work. '
              'The first paired summary replaces this page after the 393,216-decision rung.\n')
    last = None
    while time.time()<CLOSE:
        tick()
        reason = handoff()
        if not reason and safe(out,20):
            break
        msg = reason or 'waiting for safe resources'
        if msg != last:
            status(msg,protocol=sha(out/'protocol.json'),previous=str(OLD/'complete.json'))
            last = msg
        time.sleep(30)
    else:
        status('closed without handoff')
        return
    if time.time()>=TRAIN_STOP and not (out/'confirmation-lock.json').exists():
        status('training closed')
        return
    status('handoff verified',predecessor=sha(OLD/'complete.json'))
    dispatch = Dispatch(out,LOCAL)
    dispatch.gate = gate()
    with dispatch as d:
        schedule(out,d)
    save(out/'complete.json',dict(at=stamp(),verdict=sha(out/'verdict.json')))
    status('finished',verdict=sha(out/'verdict.json'))


if __name__ == '__main__':
    main()
