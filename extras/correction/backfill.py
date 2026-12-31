"""Generic service entry point. Does not own, request or modify the matrix lease."""
import os,sys,json,time,subprocess,traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent
HOME=HERE.parents[2]
POP=HOME/'rl-population/extras/population'
CAP=HOME/'rl-depth/extras/fixed_race'
# This entry point runs from rl-hpo/extras, with the registered generic interpreter.
sys.path.insert(0,str(CAP))
from admitted_hpo import LIMIT, Backfill, Gate, runner
sys.path.append(str(HERE.parent))
from correction.ledger import Board, allowed, allocate, atomic, keyfile, generation
from correction.provenance import LOCAL,TRAIN_END,CLOSE
import importlib.util
spec=importlib.util.spec_from_file_location('original_population_backfill',POP/'backfill.py')
pop=importlib.util.module_from_spec(spec)
spec.loader.exec_module(pop)

def visible(pid,group):
    try:
        args=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
        return str(pid) in (group/'cgroup.procs').read_text().split() and bool({b'hpo.fit',b'hpo.score'}.intersection(args))
    except (ProcessLookupError,FileNotFoundError):
        return False

class Priority(Gate):
    def demand(self):
        upstream=super().demand()
        try:
            return self.campaign.allocate(upstream)
        except Exception:
            traceback.print_exc()
            # Do not take the registered generic coordinator down on a correction failure.
            return min(LIMIT,upstream+len(self.campaign.visual)+len(self.campaign.children))

class Campaign(Backfill):
    def __init__(self,*a):
        super().__init__(*a)
        self.gate=Priority(self.gate.root)
        self.gate.campaign=self
        self.children={}
        self.visual={}
        self.board=Board()
        self.cooldown=0
        self.healthy=False

    def resources(self):
        ok,u=super().resources()
        self.board.reconcile()
        self.usage=u
        self.healthy=ok and Path('/mnt/shared').is_mount() and allowed(u['shared'],u['local'],u['projected'],8)
        if not self.healthy:self.yield_training(0)
        return ok,u

    def launch_corrected(self,r):
        t=self.board.claim(r['id'])
        if not t:return
        marker=LOCAL/'yield'/t
        token='hpo.fit' if r['training'] else 'hpo.score'
        try:
            with keyfile(LOCAL/'logs',r['id'],'.log').open('ab') as log:
                proc=subprocess.Popen([str(HERE/'go'),'-m','correction.worker',t,token],stdout=log,stderr=log)
            self.board.bind(t,proc.pid)
            self.children[t]=(proc,marker,r,time.monotonic(),None)
            group=Path(self.gate.generic_cgroup.read_text().strip())
            for _ in range(20):
                if visible(proc.pid,group):return
                if proc.poll() is not None:break
                time.sleep(.002)
            # Refuse to release the shared admission lock with an invisible worker.
            if proc.poll() is None:
                proc.kill()
                proc.wait()
                (LOCAL/'hold').touch()
                raise RuntimeError('invisible child, correction paused')
        except BaseException:
            if t not in self.children:self.board.end(t,'error',traceback.format_exc())
            raise

    def allocate(self,upstream):
        now=time.time()
        for i,proc in list(self.visual.items()):
            if proc.poll() is not None:
                if proc.returncode:self.cooldown=now+60
                del self.visual[i]
        for t,(p,m,r,started,last) in list(self.children.items()):
            if p.poll() is not None:
                self.board.end(t,'error',f'worker exited {p.returncode} before acknowledgement')
                del self.children[t]
                continue
            # Durable age is advanced only after a verified state packet or a sealed batch.
            hb=LOCAL/'beats'/t
            age=hb.stat().st_mtime_ns if hb.is_file() else 0
            if age!=last:
                self.children[t]=(p,m,r,time.monotonic(),age)
            elif time.monotonic()-started>(900 if r['training'] else 7200):
                p.kill()
        goal=pop.target() if self.healthy and now>self.cooldown else 0
        active={r['id'] for _,_,r,_,_ in self.children.values()}
        ready=self.board.eligible(LIMIT)
        busy=len(self.children)
        work=0 if not self.healthy or (LOCAL/'hold').exists() else busy+len(ready)
        v,c,g,free=allocate(upstream,goal,work,len(self.active),len(self.visual),busy,LIMIT)
        if not self.healthy:g=0
        # Busy correction jobs that the visual queue needs must yield too.
        ordered=sorted(self.children.values(),key=lambda q:(q[2]['rank'],q[3]))
        for j,(proc,m,r,_,_) in enumerate(ordered):
            if j>=c or (r['training'] and now>=TRAIN_END) or now>=CLOSE:
                m.touch(exist_ok=True)
        for i in range(v):
            if not free:break
            if i in self.visual:continue
            with (pop.LOCAL/'evaluation.log').open('ab') as log:
                self.visual[i]=subprocess.Popen([str(POP/'go'),'-m','population.scoring','--slot','hpo.score',str(i)],
                           stdout=log,stderr=log)
            free-=1
        for r in ready[:max(0,min(free,c-busy))]:
            if r['id'] not in active:self.launch_corrected(r)
        info=dict(at=now,pid=os.getpid(),count=v,critic_requested=upstream,generic=len(self.active),
                  generic_budget=g,visual=len(self.visual),corrected=len(self.children),target=c,
                  healthy=self.healthy,usage=self.usage,workers={t:p.pid for t,(p,*_) in self.children.items()})
        atomic(LOCAL/'grant.json',info)
        atomic(pop.LOCAL/'grant.json',info)
        return LIMIT-g

if __name__=='__main__':
    assert LIMIT==21
    for folder in ('yield','beats','logs'): (LOCAL/folder).mkdir(parents=True,exist_ok=True)
    runner.Campaign=Campaign
    runner.main()
