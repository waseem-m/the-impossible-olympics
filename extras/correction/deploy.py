"""Versioned rollout to new PIDs only. Never opens or changes a historical coordinator."""
import subprocess
from . import guard,admission,closeout
from .inventory import read,HOME
from .ledger import Board,atomic
from .provenance import EXTRAS,LOCAL,OUT,check,checksum,digest,sources

def git(*args):
    return subprocess.check_output(['git',*args],cwd=EXTRAS,text=True,timeout=45).strip()

def rollout():
    b=Board()
    base=git('rev-parse','HEAD')
    check(git('branch','--show-current'),closeout.LOCAL_BRANCH,'approved checkout')
    check(git('status','--porcelain','--untracked-files=no'),'','committed tree')
    check(closeout.git('ls-remote',closeout.REMOTE,'refs/heads/'+closeout.BRANCH).split()[0],base,'reviewed PR source')
    check(checksum(HOME/'rl-correction/extras/correction/go'),checksum(EXTRAS/'correction/go'),'same exec router')
    if not (guard.HOME/'enabled').exists():raise ValueError('router disabled')
    trial=guard.receipt(b,'audit41/core/pilot')[0]
    cert=read(EXTRAS/'correction/compatibility.json')
    check(digest(cert['consumer']),trial['writer'],'pilot writer')
    check(cert['consumer'],sources(),'pinned scientific implementation')
    check(digest(read(OUT/'protocol.json')),cert['registration'],'original protocol')
    files={f:checksum(EXTRAS/f) for f in git('ls-files','*.py','population/web/*','correction/*.html',
             'correction/compatibility.json','run','correction/go','correction/play').splitlines()}
    for k,v in sources().items():check(files[k],v,'source '+k)
    cfg=dict(path=str(EXTRAS),all=True,head=base,files=files,semantics=trial['semantics'],
             writer=trial['writer'],protocol=checksum(OUT/'protocol.json'),
             lineage=checksum(OUT/'lineage.json'),prior_gates=checksum(OUT/'gates.json'))
    for key in ('G1','G2','G3','G4','G5','G8','G9','G10'):
        for test in guard.GATES[key]:
            if not guard.verify_gate(b,test,cfg):raise ValueError('incomplete compatibility check '+test)
    # The registrar never grants science or delivery. Every change disarms first.
    admission.arm(b)
    if guard.ACTIVE.exists():
        atomic(guard.HOME/('previous-'+checksum(guard.ACTIVE)+'.json'),read(guard.ACTIVE))
    atomic(guard.ACTIVE,cfg)
    build=checksum(guard.ACTIVE)
    guard.build_info()
    atomic(guard.HOME/'publication-intent.json',dict(branch=closeout.BRANCH,head=base,build=build))
    admission.arm(b,build)
    b.db.close()
    print(guard.tick())
if __name__=='__main__':rollout()
