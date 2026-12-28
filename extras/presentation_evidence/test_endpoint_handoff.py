"""Real dispatcher ticks and leased forked children on disposable boards only."""
from contextlib import closing, nullcontext
import fcntl
import multiprocessing
import os
from pathlib import Path
import sqlite3
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import arena, dispatch, endpoint as ep, safety
from . import endpoint_ledger as ledger, endpoint_worker as worker, first_batch, leases
from .safety import LOCAL, atomic, data, digest, sha
from .test_dispatch import SPACE, ready, signal
from .test_scoring import disposable


def tiny_report(lease,spec,index):
    lease.validate()
    root=ep.directory(lease.workspace)
    rows=ledger.read_group(root,spec,index,worker.inputs.validate,lease.validate)
    p=root/"reports"/str(index+1)/"verified.json"
    atomic(p,dict(rows=digest(rows)))
    ledger.acknowledge(root,spec,index,sha(p),lease.validate)


class EndpointHandoff(unittest.TestCase):
    def setUp(self):
        w=self.work=Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.local=w/LOCAL
        self.root,self.pop=arena.folders(w)
        self.output=ep.directory(w)
        seal=self.enterContext(disposable(w))
        self.root.mkdir(parents=True)
        self.pop.mkdir()
        self.db=self.enterContext(closing(sqlite3.connect(self.pop/"board.sqlite",isolation_level=None)))
        self.db.executescript("""CREATE TABLE jobs(id TEXT,status TEXT);
            CREATE TABLE refs(job TEXT,name TEXT);
            INSERT INTO refs VALUES ('test','custom-1');
            INSERT INTO jobs VALUES ('test','ready');""")
        self.file=self.pop/"enabled"
        self.file.write_text(f"{arena.END}\n")
        self.stamp=arena.stamp(self.file)
        now=time.time()
        self.enterContext(patch.object(arena,"RETURN_BY",now+600))
        self.enterContext(patch.object(ep,"window",return_value=True))
        self.enterContext(patch.object(ep,"before_stop",return_value=True))
        self.enterContext(patch.object(dispatch,"scoring_stop",return_value=now+600))
        self.enterContext(patch.object(ep.freeze,"scoring_stop",return_value=now+600))
        arena.hold(w,now,True)
        self.permit=["build","permit"]
        with closing(sqlite3.connect(self.root.parent/"supplement/work.sqlite")) as db,db:
            db.execute("UPDATE batches SET status='done', token=id, packet=id, finished=?",(now,))
        proof=self.root/"first-verified.json"
        atomic(proof,dict(full=True))
        atomic(self.root/"retired.json",dict(retired=True))
        atomic(self.root/"transferred",dict(retired=sha(self.root/"retired.json")))
        atomic(w/"rl-distill-hpo-local/capacity/sd-finished",b"")
        atomic(self.local/"r41/status41.json",dict(at=now,science="permit"))
        atomic(self.local/"status.json",ready(now))
        atomic(w/"runner/run",b"simulator")
        atomic(self.local/"r41/active.json",dict(path=str(w/"runner"),semantics="fake"))
        approval=dict(registration=seal,permission=self.permit,workers=leases.LIMIT,
                      drivers={},launcher=sha(w/"runner/run"))
        atomic(self.root/"approved.json",approval)
        self.ctx=multiprocessing.get_context("fork")
        self.children=[]
        self.interrupt=self.ctx.Event()
        self.waiting=self.ctx.Event()
        self.resume=self.ctx.Event()
        self.addCleanup(self.cleanup_children)
        self.visual=0
        self.demands=[]
        self.group=w/"group"
        atomic(self.group/"cgroup.procs",str(os.getpid()).encode())
        atomic(w/"group-file",str(self.group).encode())
        (w/"rl-hpo-local").mkdir()
        self.enterContext(patch.dict(os.environ,OLYMPICS_CAPACITY_DIR="fixture"))
        self.enterContext(patch.object(Path,"is_mount",return_value=True))
        self.enterContext(patch.object(leases.shutil,"disk_usage",return_value=SimpleNamespace(free=SPACE)))
        groups=[[ledger.TRIAL]]
        inputs=dict(version=ep.VERSION,semantics="fake",participants={ledger.TRIAL:{}},
            scenarios={str(n):[dict(key=k,tier="nominal",repeats=n//24,distance=n,
                layout=[[j,12] for j in range(n//8)],dt=.002,start=str(k),physics="test")
                for k in range(16)] for n in (24,48)})
        self.spec=dict(inputs,groups=groups,panel=seal,smoke=ep.SMOKE,tests="tests")
        self.review_panel=worker.review_panel
        registration=ledger.initialize(self.output,self.spec)
        for folder in ("authorization","beats","reports"):
            (self.output/folder).mkdir()
        atomic(self.root/ep.ENTRY,dict(registration=registration,tests="tests",panel=seal,
                                     science=self.permit,version=ep.VERSION))
        for mod,key,value in (
            (dispatch,"closed",(0,True,True)), (dispatch,"science",self.permit),
            (ep,"science",self.permit), (ep.qualification,"verified_tests","tests"),
            (ep.handover,"release",dict(ready=True)), (ep.qualification,"clearance",approval),
            (dispatch,"revisions",{}), (first_batch,"stage","full"),
            (leases,"_binding",self.permit), (worker.inputs,"build",inputs),
            (worker,"review_panel",dict(cohorts=12)), (worker,"parity",dict(smoke_races=3))):
            self.enterContext(patch.object(mod,key,return_value=value))
        self.enterContext(patch.object(ep,"GROUPS",groups))
        self.enterContext(patch.object(worker.inputs,"judge",self.judge))
        self.enterContext(patch.object(worker,"report",tiny_report))
        self.enterContext(patch.object(dispatch,"launch",self.launch))
        self.restart()

    def judge(self,w,spec,ident,distance):
        def race(case):
            if distance==48 and case["key"]==3 and self.interrupt.is_set():
                self.waiting.set()
                if not self.resume.wait(12):
                    raise RuntimeError("Fixture failed to release simulated race")
            # A committed prefix must not be resimulated after a dispatcher restart.
            (w/f"attempt-{distance}-{case['key']}").touch(exist_ok=False)
            return dict(case,elapsed=4.,commands=500,finish=True,time=4.,
                        metres=distance,peak=distance,prefix=distance//8,failure=None)
        return race

    def launch(self,w,module,group,token,script):
        self.assertEqual(script,"endpoint_worker.py")
        self.assertEqual(w,self.work)
        def child():
            os.sched_setscheduler(0,os.SCHED_IDLE,os.sched_param(0))
            raise SystemExit(worker.run(w,token))
        proc=self.ctx.Process(target=child)
        proc.start()
        self.children.append(proc)
        return SimpleNamespace(pid=proc.pid,poll=lambda:proc.exitcode,terminate=proc.terminate)

    def cleanup_children(self):
        self.resume.set()
        for child in self.children:
            child.join(2)
            if child.is_alive():
                child.kill()
                child.join()
            child.close()

    def restart(self):
        if hasattr(self,"ctl"):
            self.ctl.lock.close()
        gate=SimpleNamespace(generic_cgroup=self.work/"group-file",lock=nullcontext,demand=lambda:0,
                             workers=lambda:sum(p.is_alive() for p in self.children))
        mod=SimpleNamespace(LOCAL=self.local,pop=SimpleNamespace(LOCAL=self.pop),atomic=atomic,
                            Board=lambda:None,Gate=lambda _:gate)
        case=self
        class Protected:
            def resources(self):
                pass
            def allocate(self,demand):
                case.demands.append(case.visual)
                grant=dict(signal(time.time()),pid=os.getpid(),count=case.visual,visual=case.visual,
                           generic=len(self.active),generic_budget=21-case.visual)
                for folder in (mod.LOCAL,mod.pop.LOCAL):
                    mod.atomic(folder/"grant.json",grant)
                return case.visual
        mod.Campaign=Protected
        self.ctl=dispatch.dispatcher(self.work,mod)
        self.addCleanup(self.ctl.lock.close)
        if not (self.root/ep.PANEL).exists():
            self.ctl.pool.publish(None,time.time())
            atomic(self.local/"grant.json",dispatch.grant_view(dict(signal(time.time()),pid=os.getpid()),
                   self.ctl.pool.epoch,0))

    def step(self,stage,rc=0):
        n=len(self.children)
        self.ctl.tick()
        self.assertEqual(len(self.children),n+1,data(self.output/"status.json"))
        self.assertEqual(self.ctl.pool.stage,stage)
        self.assertEqual(data(self.local/"grant.json")["generic_budget"],0)
        if rc is not None:
            child=self.children[-1]
            child.join(15)
            self.assertEqual(child.exitcode,rc)

    def restore(self):
        self.ctl.tick()
        self.assertTrue((self.root/ep.PANEL).exists(),data(self.root/"status.json"))
        self.assertEqual(data(self.root/"status.json")["reason"],"Panel complete")
        self.restart()
        self.ctl.tick()
        self.assertTrue(arena.tick(self.work,time.time()))
        self.assertEqual(self.stamp,arena.stamp(self.file))
        self.ctl.tick()
        self.assertEqual(len(self.children),0)
        self.assertFalse((self.root/"terminal.json").exists())
        atomic(self.root.parent/"status.json",dict(at=time.time(),blocks=dict(supplementary=12)))

    def test_endpoint_drain_restoration_and_restart(self):
        self.restore()
        self.step("review")
        self.step("trial")
        self.assertEqual(ledger.state(self.output,self.spec)["done"],1)
        # Lost parent after committed trial but before recording its successful exit.
        self.restart()
        self.step("trial")
        self.assertEqual(len(list(self.work.glob("attempt-24-*"))),16)
        self.step("score-0")
        self.step("report-0")
        self.restart()
        self.ctl.tick()
        self.assertEqual(data(self.output/"status.json")["stage"],"complete")
        self.assertTrue(ledger.state(self.output,self.spec)["complete"])
        self.assertEqual(len(list(self.work.glob("attempt-*"))),32)
        self.assertEqual(data(self.local/"grant.json")["supplementary"],0)
        self.assertFalse((self.root/"protected-only").exists())
        self.assertFalse((self.root/"terminal.json").exists())
        self.assertEqual(len(self.children),5)

    def test_endpoint_panel_busy_repeated_then_recover(self):
        self.restore()
        status=self.root.parent/"status.json"
        atomic(status,dict(data(status),verified_at=time.time()))
        initial=ep.inventory(self.root.parent/"supplement")
        with closing(sqlite3.connect(self.local/"work.sqlite")) as db:
            db.executescript("""CREATE TABLE r41_arm(k,build); INSERT INTO r41_arm VALUES(1,'build');
                CREATE TABLE r41_permit(k,science); INSERT INTO r41_permit VALUES(1,'permit');""")
        # Use the real panel reader and science() wrapper in disposable children.
        # The lock exists only during that call, never during grant rechecks.
        def contested(w):
            self.assertEqual(w,self.work)
            with closing(sqlite3.connect(self.local/"work.sqlite")) as db:
                db.execute("BEGIN EXCLUSIVE")
                try:
                    return safety.science(w)
                except safety.Hold as failure:
                    self.assertEqual(failure.__cause__.sqlite_errorcode,sqlite3.SQLITE_BUSY)
                    (w/("busy-"+str(os.getpid()))).touch()
                    raise

        with patch.object(worker,"review_panel",self.review_panel), \
                patch.object(worker.summary,"science",contested):
            for i in range(ledger.LIMIT+1):
                self.step("review",75)
                self.ctl.tick()
                self.assertEqual(len(list(self.work.glob("busy-*"))),i+1)
                self.assertEqual(self.ctl.pool.failures,0)
                self.assertFalse((self.output/"protected-only").exists())
                self.assertFalse((self.output/"authorization/review.json").exists())
                self.assertEqual(data(self.local/"grant.json")["supplementary"],0)
                with closing(sqlite3.connect(self.output/"work.sqlite")) as db:
                    self.assertEqual(db.execute("SELECT sum(errors),count(owner) FROM batches").fetchone(),(0,0))
                self.ctl.pool.blocked_until=0  # skip only the disposable cooldown
        # Require the same permission query to succeed before returning the
        # usual fixture's verified cohorts to the real parent dispatcher.
        fixture_review=worker.review_panel
        def recovered(w,check):
            self.assertEqual(safety._binding(self.local),tuple(self.permit))
            return fixture_review(w,check)
        with patch.object(worker,"review_panel",recovered):
            self.step("review")
        self.step("trial")
        self.step("score-0")
        self.step("report-0")
        self.ctl.tick()
        self.assertEqual(ep.inventory(self.root.parent/"supplement"),initial)
        self.assertTrue(ledger.state(self.output,self.spec)["complete"])
        self.assertEqual(len(list(self.work.glob("attempt-*"))),32)
        self.assertEqual(self.ctl.pool.failures,0)

    def test_endpoint_arena_preemption_and_rollback(self):
        self.restore()
        self.db.execute("UPDATE jobs SET status='pending'")
        self.visual=8
        self.ctl.tick()
        self.assertEqual(len(self.children),0)
        self.assertEqual(self.demands[-1],8)
        self.db.execute("UPDATE jobs SET status='ready'")
        self.visual=0
        self.step("review")
        self.step("trial")
        self.interrupt.set()
        self.step("score-0",None)
        self.assertTrue(self.waiting.wait(10))
        self.db.execute("UPDATE jobs SET status='busy'")
        self.visual=8
        self.ctl.tick()
        grant=data(self.local/"grant.json")
        self.assertEqual((grant["visual"],grant["supplementary"],grant["generic"]),(8,1,0))
        self.resume.set()
        self.children[-1].join(12)
        self.assertEqual(self.children[-1].exitcode,75)
        self.assertEqual(ledger.state(self.output,self.spec)["done"],1)
        self.ctl.tick()
        self.assertEqual(data(self.local/"grant.json")["supplementary"],0)
        self.db.execute("UPDATE jobs SET status='ready'")
        self.visual=0
        (self.output/"withdrawn").touch()
        self.restart()
        self.ctl.tick()
        self.assertEqual(len(self.children),3)
        self.assertEqual(self.stamp,arena.stamp(self.file))

    def test_endpoint_repeated_transient_holds_resume_exactly_once(self):
        """The next validation after each injected denial would succeed."""
        self.restore()
        self.step("review")
        self.step("trial")
        real_record, real_check = ledger._record, leases.production_check
        faults=("counts","dashboard","epoch","counts","dashboard","epoch")
        for i,kind in enumerate(faults,1):
            inject=False
            def record(*args,**kwargs):
                nonlocal inject
                result=real_record(*args,**kwargs)
                if not kwargs.get("finish") and len(args[4]["rows"])==i:
                    inject=True
                return result
            def check(w,state,now):
                nonlocal inject
                if not inject:
                    return real_check(w,state,now)
                inject=False
                if kind=="dashboard":
                    with (self.root.parent/"refresh.lock").open("w") as lock:
                        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                        worker.ec.idle(w)
                elif kind=="epoch":
                    real_check(w,dict(state,epoch="previous"),now)
                else:
                    real_check(w,dict(state,leases={}),now)
                raise AssertionError("Transient fault was ignored")
            with patch.object(ledger,"_record",record),patch.object(leases,"production_check",check):
                self.step("score-0",75)
            self.ctl.tick()  # reap and retain a physical zero grant during backoff
            self.assertEqual(self.ctl.pool.failures,0)
            self.assertFalse((self.output/"protected-only").exists())
            self.assertEqual(data(self.local/"grant.json")["supplementary"],0)
            with closing(sqlite3.connect(self.output/"work.sqlite")) as db:
                self.assertEqual(db.execute("SELECT sum(errors) FROM batches").fetchone(),(0,))
            self.assertEqual(len(list(self.work.glob("attempt-48-*"))),i)
            # Fast-forward only this fixture's 10 s cooldown.
            self.ctl.pool.blocked_until=0
        self.restart()
        self.step("score-0")
        self.step("report-0")
        self.ctl.tick()
        self.assertEqual(ledger.state(self.output,self.spec)["done"],2)
        self.assertTrue(ledger.state(self.output,self.spec)["complete"])
        # judge() uses exclusive files for each key. Re-simulation would fail.
        self.assertEqual(len(list(self.work.glob("attempt-*"))),32)

    def test_endpoint_rollback_overrides_successful_restore(self):
        self.restore()
        self.step("review")
        ep.handover.terminal(self.root,"Emergency operator rollback")
        self.ctl.tick()
        self.restart()
        self.ctl.tick()
        self.assertEqual(len(self.children),1)
        self.assertFalse((self.output/"authorization/trial.json").exists())
        self.assertTrue((self.root/"terminal.json").exists())
        self.assertTrue((self.root/"protected-only").exists())
        self.assertEqual(self.stamp,arena.stamp(self.file))
        self.assertEqual(data(self.local/"grant.json")["generic_budget"],0)
