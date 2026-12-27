"""Validate each real recovery state and resume only new copies."""
import time
from unittest.mock import patch

import torch

from critic_study import core, learning
from finish_line import data, practice
from fixed_race.distill_hpo import check_packets
from hpo import fit
from tier1.common import read, save, safe_write, sha, stamp
from .design import START, STEP, RUNS, path, label, seed_path


def preflight(out, run):
    started=time.monotonic()
    torch.set_num_threads(1)
    base=out/'preflight'/label(run,START)
    source=seed_path(out,base/'whole',run)
    initial=base/'whole'/f'state-{START}.pt'
    job=read(base/'whole/job.json')
    packet=torch.load(initial,map_location='cpu',weights_only=False)
    assert packet['age']==START and packet['optimizer']['state'] and packet['job_sha']==source['job']
    assert packet['updates']==START//practice.STRIDE*job['cfg']['epochs']
    with patch.object(fit,'make_environment',practice.environment):
        model=fit.create(job)
        fit.restore(model,packet)
        safe_write(base/'roundtrip.pt',lambda f:torch.save(fit.packet(model),f),replace=True)
        model.env.close()
    check_packets(initial,base/'roundtrip.pt')
    end=START+2*practice.STRIDE
    for mode,marks in [('whole',[end]),('split',[end-practice.STRIDE,end])]:
        dest=base/mode
        seed_path(out,dest,run)
        for age in marks:
            if not (dest/f'cost-{age}.json').is_file():
                practice.train(dest,age)
            core.verify_checkpoint(dest,age)
    check_packets(*(base/m/f'state-{end}.pt' for m in ('split','whole')))
    save(base/'pass.json',dict(at=stamp(),source=source['state'],updates=packet['updates'],
        replay_decisions=4*practice.STRIDE,end=end,seconds=time.monotonic()-started))


def train(out,run,age):
    dest=path(out,run)
    source=seed_path(out,dest,run)
    assert read(out/'preflight'/label(run,START)/'pass.json')['source']==source['state']
    now,state=fit.latest(dest)
    assert state and age-STEP<=now<=age
    practice.train(dest,age)
    if time.time()<core.TRAIN_STOP:
        core.verify_checkpoint(dest,age)


def record(out,run,age):
    from .design import locate
    p,w,s=run
    dest=locate(out,p,w,s,age)
    r=data.snapshot(dest/f'policy-{age}.json',f'{p}-w{w}-{s}')
    assert r['checksum']==read(dest/f'cost-{age}.json')['policy_sha']
    return dict(r,base_id=p,critic=w,arm=core.BLOCKS[p][0])


def score(out,run,age,stage,n):
    assert stage in ('dev','validation')
    r=record(out,run,age)
    data.evaluate(out,stage,n,label(run,age),r)


def work(out,age):
    producers=[]
    after={}
    for run in RUNS:
        dest=path(out,run)
        marker=dest/f'cost-{age}.json'
        producers.append((marker,train,(out,run,age)))
        i=label(run,age)
        probe=out/'diagnostics'/f'{i}.json'
        # Score each finished career while slower ones continue. Use long jobs first.
        after[marker]=[(data.receipt(out,t,n,i),score,(out,run,age,t,n))
                       for t in ('validation','dev') for n in (2,1)]
        after[marker].append((probe,learning.probe,(dest,age,probe)))
    return producers,after


def verify_rung(out,age):
    manifest={}
    for run in RUNS:
        dest=path(out,run)
        hashes=core.verify_checkpoint(dest,age)
        for key in ('state','policy'):
            manifest[str((dest/f'{key}-{age}.pt').relative_to(out))]=hashes[key]
        manifest[str((dest/f'cost-{age}.json').relative_to(out))]=hashes['cost']
        i=label(run,age)
        probe=out/'diagnostics'/f'{i}.json'
        assert read(probe)['state']==hashes['state']
        manifest[str(probe.relative_to(out))]=sha(probe)
        for t in ('dev','validation'):
            for n in (1,2):
                core.verify_rows(out,t,n,i,record(out,run,age))
                receipt=data.receipt(out,t,n,i)
                manifest[str(receipt.relative_to(out))]=sha(receipt)
    data.freeze(out/'rungs'/f'{age}.json',manifest)
