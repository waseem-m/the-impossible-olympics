"""Tiny isolated development-only parity and optimizer-resumption gate."""
from pathlib import Path
from tempfile import mkdtemp
from .provenance import EXTRAS, LOCAL, semantics, checksum
from tier1.common import read
from finish_line import practice
from finish_line.data import freeze
from critic_study.learning import trial
from fixed_race.distill_hpo import check_packets

def pilot():
    work=Path(mkdtemp(prefix='pilot-',dir=LOCAL))
    ref=EXTRAS.parents[1]/'rl-final/extras/results/artifacts/final-robustness-v1/training/Fast-B-speed0.1-gae0.995-kl0/209101/job.json'
    parent=read(ref)['parent']
    practice.preflight(work,{'Fast':parent})
    receipts={}
    for width in (64,128,256):
        job=practice.spec(parent,209101,'B')
        job['cfg']['critic']=width
        proof=trial(job)
        if receipts and proof!=receipts[64]['rollout']:raise ValueError('actor parity failed')
        n=practice.STRIDE
        for mode,ends in [('whole',(2*n,)),('split',(n,2*n))]:
            run=work/str(width)/mode
            freeze(run/'job.json',job)
            for end in ends:practice.train(run,end)
        check_packets(*(work/str(width)/mode/f'state-{2*n}.pt' for mode in ('whole','split')))
        receipts[width]=dict(rollout=proof,steps=2*n,sha=checksum(run/f'policy-{2*n}.pt'))
    return dict(semantics=semantics(),work=str(work),pairs=receipts)
