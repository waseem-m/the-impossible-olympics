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

PENDING=guard.HOME/'access-deploy.json'

def hold_new_access(b,expected):
    # In-flight or previously started jobs require a separate provenance review.
    with b.transaction():
        rows=list(b.db.execute("SELECT t.status,t.token FROM task t WHERE t.kind='access'"))
        check(len(rows),expected,'Access inventory')
        if any(status not in ('ready','wait-access') or token for status,token in rows):
            raise ValueError('Access already started')
        if b.db.execute("select 1 from attempt a join task t on t.id=a.id where t.kind='access'").fetchone():
            raise ValueError('prior Access attempt')
        b.db.execute("UPDATE task SET status='wait-access' WHERE kind='access' and status='ready'")

def stage(follow=False):
    """Build checked in an isolated checkout. Never change production on a test failure."""
    cfg=candidate()
    b=Board()
    if any(b.db.execute('select science,delivery from r41_permit').fetchone()):
        raise ValueError('cannot stage under an existing science grant')
    if follow:
        for gate in ('G6','G7'):
            for k in guard.GATES[gate]:
                if not b.db.execute("select 1 from task where id=? and kind='audit41'",('audit41/'+k,)).fetchone():
                    raise ValueError('missing predecessor '+k)
        hold_new_access(b,read(OUT/'lineage.json')['summary']['access'])
    admission.arm(b)
    admission.install(b)
    tasks={}
    tag='r413-'+cfg['head'][:12]
    for tests in guard.GATES.values():
        for key in tests:
            if key.startswith('proof/') and not follow:continue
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
    if not follow:atomic(guard.HOME/'chain-build.json',cfg)
    # Two runnable checks at most, even on repeated scheduling. Seals resume
    # in the same diagnostic ledgers and only after the current case returns.
    with b.transaction():
        for key in tasks:
            if tasks[key]==tag:
                # The original chains own their ledgers until normal completion.
                # Their versioned successors validate the same files without replay.
                deps=['audit41/'+key] if follow and key.startswith('proof/') else []
                b.add(guard.task_name(key,cfg),'audit41',2 if follow else 0,
                      dict(name=key.split('/')[-1]),deps)
        for r in b.db.execute("select token from task where kind='audit41' and id like 'audit41/proof/%' and status='active'"):
            if resume and not follow:(LOCAL/'yield'/r[0]).touch(exist_ok=True)
    if follow:
        atomic(PENDING,dict(build=checksum(prev),prior=checksum(guard.ACTIVE)))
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
    if 'proof/chain-negative' in cfg['tasks']:
        with b.transaction():
            check(checksum(guard.ACTIVE),build,'active Access reader')
            b.db.execute("UPDATE task SET status='ready' WHERE kind='access' AND status='wait-access'")
        if PENDING.exists():PENDING.replace(guard.HOME/'handoffs'/(base+'-activated.json'))
    b.db.close()
    print(guard.tick())
def advance():
    # Status timer only. The regular rollout verifies every receipt before switching.
    if not PENDING.exists():return
    record=read(PENDING)
    it=guard.HOME/'check-build.json'
    check(checksum(it),record['build'],'staged identity')
    if checksum(guard.ACTIVE) not in (record['prior'],record['build']):
        raise ValueError('unexpected deployment predecessor')
    cfg=read(it)
    check(cfg['path'],str(EXTRAS),'staged checkout')
    b=Board()
    try:
        for key in cfg['tasks']:
            if key.startswith('proof/'):continue  # G6 and G7 stay mandatory for science.
            row=b.db.execute('SELECT status FROM task WHERE id=?',(guard.task_name(key,cfg),)).fetchone()
            if row is None or row[0]!='done':return
    finally:b.db.close()
    rollout()

if __name__=='__main__':
    import sys
    if sys.argv[1:]==['stage']:stage()
    elif sys.argv[1:]==['follow']:stage(follow=True)
    elif sys.argv[1:]==['advance']:advance()
    elif not sys.argv[1:]:rollout()
    else:raise SystemExit('usage: correction.deploy [stage|follow|advance]')
