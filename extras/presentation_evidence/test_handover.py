"""Fault injection in isolated ledgers only. No service or campaign mutations."""
from contextlib import contextmanager
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from . import activation as ops, handover as h, leases, recovery
from .safety import Hold, atomic, data, digest, require, sha


def proof(path, binding):
    doc = dict(at=time.time()-1,expires=time.time()+120,compatibility=digest(binding),checks={})
    for name in h.GATES:
        p = path/"tests"/(name+".json")
        result = dict(gate=name, compatibility=digest(binding), passed=True, skips=0, checks=1)
        if name=="zero-delay":
            result.update(protected_wait_increase=0,unaccounted=0,over_limit=0,refill_after_fence=0)
        if name=="recovery":
            result.update(actual_ppo=True,age_regressions=0,families=4,exact=True)
        if name=="pilot":
            result.update(completed_cohorts=1,generic_starts=0,actual_simulator=True,
                          events=4,both_lengths=True)
        atomic(p,result)
        doc["checks"][name] = dict(report=str(p),sha=sha(p))
    return doc


class Original:
    """An always-refilling dispatcher, a protected queue and a transfer owner."""
    def __init__(self, workspace):
        self.workspace = workspace
        self.root = leases.directory(workspace)
        self.revision = dict(registration="fixture", drivers=1)
        self.report = proof(workspace,self.revision)
        self.generic = 21
        self.held = self.fenced = self.guard_active = self.staged = False
        self.protected = self.spent = self.refill = 0
        self.delivery = self.commit = False
        self.fail = None
        self.history = []

    def event(self, phase):
        self.history.append(phase)
        if self.fail==phase:
            self.fail=None
            raise OSError(phase)

    def tick(self):
        if not self.fenced and not self.commit:
            self.refill += 21-self.generic
            self.generic = 21

    def eligible(self):
        require(not self.protected,"Pending protected admissions")

    def compatibility(self):
        return self.revision.copy()

    def clearance(self):
        return self.report

    @contextmanager
    def guard(self):
        self.guard_active = True
        try:
            yield
        finally:
            self.guard_active = False

    def fence(self):
        assert self.guard_active and not self.protected
        self.fenced = True
        return {"tasks":self.generic}

    def drain(self, initial):
        assert not self.guard_active and self.fenced
        for _ in range(initial["tasks"]):
            self.generic-=1
            self.tick()
        self.event("drain")

    def reconcile(self, initial):
        assert self.generic==0
        self.event("collect")
        self.spent=initial["tasks"]

    def snapshot(self):
        assert not self.guard_active and self.spent==21
        return dict(count=self.spent, bytes="checkpoint")

    def verify(self, x):
        assert x==self.snapshot()
        self.event("verify")

    def stage_fallback(self):
        self.staged = True

    def empty(self, initial):
        assert self.staged and self.generic==0 and self.guard_active
        self.event("empty")

    def transfer(self):
        assert not self.guard_active and (self.root/"suspended.json").exists()
        self.event("transfer")
        self.commit = True

    def protect(self):
        self.commit = self.held = True
        self.delivery = False
        self.tick()

    def verify_owner(self):
        assert self.held and self.commit
        self.event("owner")

    def enable(self,binding):
        assert binding==self.revision and self.held
        self.delivery=True

    def abandon(self):
        self.staged=self.fenced=False
        self.tick()


class HandoffTests(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.w=Path(t.name)

    def test_drains_continuously_refilling_queue_and_never_reopens_after_commit(self):
        d=Original(self.w)
        machine=h.Transaction(d)
        self.assertTrue(machine.transition())
        self.assertEqual((d.generic,d.refill,d.spent,d.delivery),(0,0,21,True))
        self.assertEqual(data(d.root/"suspended.json")["inventory"],digest(d.snapshot()))
        machine.rollback("fixture")
        for _ in range(20):
            d.tick()
        self.assertEqual((d.generic,d.delivery,d.refill),(0,False,0))
        self.assertFalse(machine.transition())
        self.assertEqual(data(d.root/"transition.json")["phase"],"protected-only")

    def test_crash_points(self):
        for phase in ("prepared","admission-fenced","drain","collect","generic-drained","verify",
                      "recovery-verified","empty","transfer","ownership-transferred","protected-only",
                      "owner","presentation"):
            with self.subTest(phase=phase):
                d=Original(self.w/phase)
                d.fail=phase
                with self.assertRaisesRegex(OSError,phase):
                    h.Transaction(d).transition()
                self.assertFalse(d.delivery)
                d.tick()
                if (d.root/"suspended.json").exists():
                    self.assertEqual((d.generic,d.refill,d.held),(0,0,True))
                    self.assertTrue((d.root/"protected-only").exists())
                else:
                    self.assertFalse(d.fenced)
                    self.assertEqual(d.generic,21)

    def test_no_early_side_effects_or_uncovered_mutations(self):
        d=Original(self.w)
        d.protected=1
        with self.assertRaises(Hold):
            h.Transaction(d).transition()
        self.assertFalse(d.root.exists())
        d.protected=0
        d.stage_fallback=lambda:d.revision.update(drivers=2)
        with self.assertRaises(Hold):
            h.Transaction(d).transition()
        self.assertFalse(d.fenced)
        self.assertEqual(d.generic,21)

    def test_each_clearance_required(self):
        d=Original(self.w)
        for k in h.GATES:
            section=d.report["checks"][k]
            path=Path(section["report"])
            old=data(path)
            for field, value in [("passed",False),("checks",0),("skips",1)]+{
                    "zero-delay":[("protected_wait_increase",1),("refill_after_fence",1)],
                    "pilot":[("actual_simulator",False),("both_lengths",False)],
                    "recovery":[("exact",False),("families",3)]}.get(k,[]):
                atomic(path,{**old,field:value})
                section["sha"]=sha(path)
                with self.assertRaises(Hold):
                    h.Transaction(d).transition()
                self.assertFalse(d.root.exists())
            atomic(path,old)
            section["sha"]=sha(path)
        for now in (d.report["at"]-1,d.report["expires"]):
            with self.assertRaises(Hold):
                h.verify_clearance(d.report,d.revision,now)
        atomic(path,b"tamper")
        with self.assertRaises(Hold):
            h.Transaction(d).transition()

    def test_all_protected_demands_veto(self):
        args=[0,0,0,0,True,True,True,0,False]
        self.assertIsNone(h.decision(*args))
        for i,v in enumerate(args):
            self.assertTrue(h.decision(*args[:i],not v,*args[i+1:]))

    def test_only_exact_generic_children(self):
        base=self.w/recovery.BASE
        mark=self.w/"rl-distill-hpo-local/capacity/yield/fit-x-100"
        fit=["python","-m","hpo.fit",str(base/"runs/x"),"100","9999",str(mark)]
        score=["python","-m","hpo.score",str(base/"requests/k.json"),str(base/"confirmed/r")]
        self.assertEqual(ops.classify(self.w,fit),("fit-x-100",str(mark)))
        self.assertEqual(ops.classify(self.w,score),("k",None))
        for bad in (fit[:-1]+["x"],fit[1:],["python","-m","correction.worker","x","hpo.fit"],
                    ["python","-m","population.scoring","hpo.score","1"]):
            with self.assertRaises(Hold):
                ops.classify(self.w,bad)

    def test_watchdog_never_wakes_committed_dispatcher_or_recycled_pid(self):
        who=leases.identity(os.getpid())
        calls=[]
        with patch.object(ops,"notify") as notify, patch.object(ops,"service_owner",return_value=who):
            ops.guard_exit(self.w,who,lambda:calls.append("restart"))
            notify.assert_called_once()
            atomic(self.w/"suspended.json",{})
            ops.guard_exit(self.w,who,lambda:calls.append("restart"))
            ops.guard_exit(self.w,[who[0],"different",who[2]],lambda:calls.append("stale"))
            notify.assert_called_once()
        self.assertEqual(calls,["restart"])

    def test_real_flock_drain_and_legacy_collect_boundary(self):
        # A private Python parent exercises the critical Linux wait state. It
        # owns no simulation or services. Only this test child receives a signal.
        cap=self.w/"capacity"
        cap.mkdir()
        (cap/"lock").touch()
        log=self.w/recovery.LOG
        log.parent.mkdir()
        log.touch()
        queue=self.w/"queue"
        queue.touch()
        child = subprocess.Popen([sys.executable,"-B","-c", """
import fcntl, os, pathlib, time
path=pathlib.Path
path('ready').touch()
time.sleep(.35)
path('tmp').write_text('persist')
os.replace('tmp','queue')
with open('capacity/lock','rb') as m:
    fcntl.flock(m,fcntl.LOCK_EX)
    path('refilled').touch()
"""],cwd=self.w)
        try:
            ops.await_true(lambda:(self.w/"ready").exists(),3)
            d=object.__new__(ops.Service)
            d.parent=leases.identity(child.pid)
            d.workspace,d.queue,d.cap=self.w,queue,cap
            d.group_pids=lambda:set()
            d.barrier=(cap/"lock").open("rb")
            initial=dict(start=0,members={},queue=queue.stat().st_ino)
            ops.notify(d.parent,ops.signal.SIGSTOP)
            d.reconcile(initial)
            self.assertFalse((self.w/"refilled").exists())
            self.assertTrue(leases.live(d.parent))
            d.barrier.close()
            child.wait(timeout=3)
            self.assertTrue((self.w/"refilled").exists())
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
            if "d" in locals() and hasattr(d,"barrier"):
                d.barrier.close()
