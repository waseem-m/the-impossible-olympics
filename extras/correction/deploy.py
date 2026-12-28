"""Versioned rollout to new PIDs only. Never opens or changes a historical coordinator."""
import subprocess
from . import guard,admission,closeout
from .inventory import read,HOME
from .ledger import Board,atomic
from .provenance import EXTRAS,LOCAL,OUT,check,checksum,digest,sources

def git(*args):
    return subprocess.check_output(['git',*args],cwd=EXTRAS,text=True,timeout=45).strip()

def candidate():
    head=git('rev-parse','HEAD')
    check(git('status','--porcelain','--untracked-files=no'),'','clean build')
    hook=HOME/'rl-correction/extras/correction/go'
    check(checksum(hook),checksum(EXTRAS/'correction/go'),'router hook')
    check(checksum(HOME/'rl-correction-seal/extras/correction/router.py'),
          checksum(EXTRAS/'correction/router.py'),'immutable bridge')
    files={f:checksum(EXTRAS/f) for f in git('ls-files','*.py','population/web/*','correction/*.html',
             'correction/compatibility.json','run','correction/go','correction/play').splitlines()}
    cert=read(EXTRAS/'correction/compatibility.json')
    check(cert['consumer'],sources(),'pinned recovery revision')
    for k,v in sources().items():check(files[k],v,'source '+k)
    trial=read(guard.HOME/'seal-build.json')
    check(digest(cert['r41']),trial['writer'],'4.1 read compatibility')
    return dict(path=str(EXTRAS),all=True,head=head,files=files,semantics=trial['semantics'],
             writer=digest(cert['consumer']),protocol=checksum(OUT/'protocol.json'),
             lineage=checksum(OUT/'lineage.json'),prior_gates=checksum(OUT/'gates.json'))

def stage():
    """Build checked in an isolated checkout. Never change production on a test failure."""
    cfg=candidate()
    b=Board()
    if any(b.db.execute('select science,delivery from r41_permit').fetchone()):
        raise ValueError('cannot stage under an existing science grant')
    admission.arm(b)
    admission.install(b)
    tasks={}
    tag='r412-'+cfg['head'][:12]
    for tests in guard.GATES.values():
        for key in tests:
            if key.startswith('proof/'):continue
            tasks[key]=tag
    prev=guard.HOME/'check-build.json'
    before=read(guard.HOME/'chain-build.json')['files']
    # A change confined to the operator's deployment command or prose cannot
    # affect the verification process. Only workers with a runtime change yield.
    resume=any(before.get(k)!=cfg['files'].get(k) for k in set(before)|set(cfg['files'])
               if k!='correction/deploy.py')
    if prev.exists():
        saved=read(prev)
        for key in tasks:
            if key not in saved['tasks']:continue
            trial=dict(cfg,tasks=saved['tasks'])
            try:valid=guard.verify_gate(b,key,trial)
            except (ValueError,KeyError,FileNotFoundError):valid=False
            if valid:tasks[key]=saved['tasks'][key]
    cfg['tasks']=tasks
    for file in (prev,guard.HOME/'chain-build.json'):
        if file.exists():atomic(guard.HOME/'builds'/(checksum(file)+'.json'),read(file))
    atomic(prev,cfg)
    atomic(guard.HOME/'builds'/(checksum(prev)+'.json'),cfg)
    atomic(guard.HOME/'chain-build.json',cfg)
    # Two runnable checks at most, even on repeated scheduling. Seals resume
    # in the same diagnostic ledgers and only after the current case returns.
    with b.transaction():
        for key in tasks:
            if tasks[key]==tag:
                b.add(guard.task_name(key,cfg),'audit41',0,dict(name=key.split('/')[-1]))
        for r in b.db.execute("select token from task where kind='audit41' and id like 'audit41/proof/%' and status='active'"):
            if resume:(LOCAL/'yield'/r[0]).touch(exist_ok=True)
    b.db.close()
    print('Verification staged',tag)

def rollout():
    b=Board()
    base=git('rev-parse','HEAD')
    check(git('branch','--show-current'),closeout.LOCAL_BRANCH,'approved checkout')
    check(git('status','--porcelain','--untracked-files=no'),'','committed tree')
    check(closeout.git('ls-remote',closeout.REMOTE,'refs/heads/'+closeout.BRANCH).split()[0],base,'reviewed PR source')
    check(checksum(HOME/'rl-correction/extras/correction/go'),checksum(EXTRAS/'correction/go'),'same exec router')
    if not (guard.HOME/'enabled').exists():raise ValueError('router disabled')
    cfg=candidate()
    staged=read(guard.HOME/'check-build.json')
    cfg['tasks']=staged['tasks']
    check(dict(cfg,path=staged['path']),staged,'tested deployment')
    check(digest(read(OUT/'protocol.json')),read(EXTRAS/'correction/compatibility.json')['registration'],'original protocol')
    for key in ('G1','G2','G3','G4','G5','G8','G9','G10'):
        for test in guard.GATES[key]:
            if not guard.verify_gate(b,test,cfg):raise ValueError('incomplete compatibility check '+test)
    # The registrar never grants science or delivery. Every change disarms first.
    admission.arm(b)
    if guard.ACTIVE.exists():
        atomic(guard.HOME/('previous-'+checksum(guard.ACTIVE)+'.json'),read(guard.ACTIVE))
    # A predecessor worker may finish after this handoff. The launch ledger
    # is authoritative for these legacy tokens even if it samples ACTIVE late.
    prior=checksum(guard.ACTIVE)
    with b.transaction():
        rows=[dict(t) for t in b.db.execute("select id,token,pid,birth,t from task where status='active' and kind!='audit41'")]
        atomic(guard.HOME/'handoffs'/(base+'.json'),dict(prior=prior,in_flight=rows))
        atomic(guard.ACTIVE,cfg)
    build=checksum(guard.ACTIVE)
    guard.build_info()
    atomic(guard.HOME/'publication-intent.json',dict(branch=closeout.BRANCH,head=base,build=build))
    admission.arm(b,build)
    b.db.close()
    print(guard.tick())
if __name__=='__main__':
    import sys
    if sys.argv[1:]==['stage']:stage()
    elif not sys.argv[1:]:rollout()
    else:raise SystemExit('usage: correction.deploy [stage]')
