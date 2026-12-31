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


from . import qualification as q, test_queue_proof


class Original:
    def __init__(self,workspace):
        self.workspace=workspace
        self.root=leases.directory(workspace)
        self.generic=21
        self.held=self.fenced=self.locked=self.committed=False
        self.protected=self.refill=0
        self.fail=None

    def event(self,phase):
        if self.fail==phase:
            self.fail=None
            raise OSError(phase)

    def eligible(self):
        require(not self.protected,"Pending protected admissions")

    def stage_fallback(self):
        self.event("install")

    @contextmanager
    def guard(self):
        self.locked=True
        try: yield
        finally:self.locked=False

    def fence(self):
        assert self.locked and not self.protected
        self.fenced=True
        return {"count":self.generic}

    def recover_fence(self,initial):
        self.fenced=True

    def drain(self,initial):
        assert not self.locked and self.fenced
        self.event("drain")
        while self.generic:
            self.generic-=1
            if not self.fenced:self.refill+=1

    def reconcile(self,initial):
        assert not self.generic
        self.event("reconcile")
        return {"proof":"live"}

    def empty(self,initial):
        assert not self.generic and self.fenced

    def commit(self,initial,proof):
        self.event("commit")
        atomic(self.root/"retired.json",proof)

    def finish_retired(self):
        self.event("transfer")
        self.held=True
        return True

    def abandon(self):
        self.fenced=(self.root/"drain.json").exists()


class HandoffTests(unittest.TestCase):
    def setUp(self):
        self.w=Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_no_protected_side_effects(self):
        owner=Original(self.w)
        owner.protected=1
        with self.assertRaises(Hold):
            h.Transaction(owner).transition()
        self.assertFalse(owner.root.exists())
        self.assertFalse(owner.fenced)
        with patch.object(ops,"service_owner",return_value=None), \
                patch.object(ops.dispatch,"closed",return_value=(1,True,True)), \
                patch.object(q,"verified_tests"),patch.object(ops,"ctl") as ctl:
            self.assertEqual(ops.monitor(ops.Service(self.w)),"mandatory work pending")
            ctl.assert_not_called()

    def test_post_commit_failures_never_refill(self):
        for phase in ("install","admission-fenced","drain","reconcile","generic-drained","commit","transfer"):
            with self.subTest(phase=phase):
                owner=Original(self.w/phase)
                owner.fail=phase
                with self.assertRaises(OSError):
                    h.Transaction(owner).transition()
                if phase!="install":
                    self.assertTrue(owner.fenced)
                self.assertTrue(h.Transaction(owner).transition())
                self.assertTrue(owner.held)
                self.assertEqual((owner.generic,owner.refill),(0,0))
                h.terminal(owner.root,"fixture")
                self.assertTrue((owner.root/"retired.json").exists())
                self.assertFalse((owner.root/"approved.json").exists())

    def test_no_scoring_without_verification(self):
        root=leases.directory(self.w)
        sample=dict(gate="pilot",passed=True,compatibility=digest({}),actual_simulator=True,
            both_lengths=True,completed_cohorts=4,events=4,generic_starts=0,skips=0,checks=120,
            roster="a"*64,namespace="b"*64)
        q.validate_pilot(sample,{})
        for key,v in (("checks",119),("events",3),("passed",False),("generic_starts",1),
                      ("both_lengths",False),("actual_simulator",False),("compatibility","b")):
            with self.assertRaises(Hold):
                q.validate_pilot(dict(sample,**{key:v}),{})
        with self.assertRaises(FileNotFoundError):q.authorize(self.w,root)
        self.assertFalse((root/"approved.json").exists())
        for n in range(3):
            q.retry(root,"temporary",1000)
            self.assertFalse((root/"terminal.json").exists())
        q.retry(root,"retries exhausted",1000)
        self.assertTrue((root/"terminal.json").exists())

    def test_late_retirement(self):
        w=self.w
        with patch.object(ops,"service_owner",return_value=None):
            svc=ops.Service(w)
            (w/recovery.LOG).parent.mkdir(parents=True)
            (w/recovery.LOG).touch()
            (w/recovery.LOG).with_name("runner.lock").touch()
            svc.queue=test_queue_proof.fixture(svc.queue.parent)
            svc.cap.mkdir(parents=True)
            (svc.cap/"generic-cgroup").write_text("/sys/fs/cgroup/fixture/"+ops.UNIT)
            (svc.cap/"sd-finished").touch()
            svc.path=w/"dropin"
            svc.path.write_text(str(ops.BOOT))
            info=lambda *a:"inactive" if "ActiveState" in a else str(ops.BOOT)
            with patch.object(ops,"ctl",side_effect=info) as cmd,patch.object(svc,"stage_fallback"), \
                    patch.object(q,"verified_tests"),patch.object(ops.time,"time",return_value=recovery.WINDOW_END+1):
                self.assertTrue(ops.monitor(svc))
                self.assertTrue(data(svc.root/"retired.json")["persistence"]["proof"]=="static")
                self.assertTrue((svc.root/"terminal.json").exists())
                self.assertTrue(all(c.args[0]=="show" for c in cmd.call_args_list))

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
            atomic(self.w/"retired.json",{})
            ops.guard_exit(self.w,who,lambda:calls.append("restart"))
            ops.guard_exit(self.w,[who[0],"different",who[2]],lambda:calls.append("stale"))
            notify.assert_called_once()
        self.assertEqual(calls,["restart"])

    def test_nonempty_linux_transition(self):
        # A real disposable process tree, fake trainers, Linux flock and inotify.
        # No service signals or campaign imports. Simulate grant lag before launches.
        w=self.w
        cap=w/"rl-distill-hpo-local/capacity"
        (cap/"yield").mkdir(parents=True)
        (cap/"lock").touch()
        log=w/recovery.LOG
        log.parent.mkdir()
        log.touch()
        queue=test_queue_proof.fixture(w/recovery.BASE)
        (w/"hpo").mkdir()
        (w/"hpo/__init__.py").touch()
        for kind in ("fit","score"):
            (w/f"hpo/{kind}.py").write_text("""
from pathlib import Path
import time
end=time.monotonic()+8
while not Path('rl-distill-hpo-local/capacity/yield/fit-x-4').exists():
    if time.monotonic()>end:raise SystemExit(1)
    time.sleep(.01)
""")
        script="""
from pathlib import Path
import subprocess, json, time, os, sys, fcntl, tempfile
q=Path(sys.argv[1])
cap=Path('rl-distill-hpo-local/capacity').resolve()
a=subprocess.Popen([sys.executable,'-m','hpo.fit',str(q.parent/'runs/x'),'4','999',str(cap/'yield/fit-x-4')])
b=subprocess.Popen([sys.executable,'-m','hpo.score',str(q.parent/'requests/k.json'),str(q.parent/'confirmed/r')])
Path('ready').touch()
time.sleep(1.5)
for p,name in ((a,'fit-x-4'),(b,'k')):
    with open('rl-hpo-local/worker-time.jsonl','a') as stream:
        print(json.dumps(dict(task=name,seconds=1,exit=p.wait(),at='test')),file=stream)
for i in range(2):
    with tempfile.NamedTemporaryFile(dir=q.parent,prefix='.writing-',delete=False) as f:
        f.write(q.read_bytes());f.flush();os.fsync(f.fileno())
    os.replace(f.name,q)
with open(cap/'lock','rb') as m:
    fcntl.flock(m,fcntl.LOCK_EX)
    Path('refilled').touch()
"""
        proc=subprocess.Popen([sys.executable,"-B","-c",script,str(queue)],cwd=w,
            env=dict(os.environ,PYTHONPATH=str(w),PYTHONDONTWRITEBYTECODE="1"))
        try:
            with patch.object(ops,"service_owner",return_value=leases.identity(proc.pid)):
                d=ops.Service(w)
                def group():
                    kids=Path(f"/proc/{proc.pid}/task/{proc.pid}/children")
                    return {int(p) for p in kids.read_text().split() if leases.identity(p)}
                d.group_pids=group
                d.arm_watch=lambda:setattr(d,"barrier",(cap/"lock").open("rb"))
                ops.await_true(lambda:(w/"ready").exists() and len(group())==2 and
                               "nanosleep" in Path(f"/proc/{proc.pid}/wchan").read_text(),4)
                with d.guard():
                    initial=d.fence()
                self.assertEqual(set(initial["members"]),{"fit-x-4","k"})
                d.drain(initial)
                proof=d.reconcile(initial)
                self.assertEqual(proof["proof"],"live")
                self.assertEqual(len(proof["replacements"]),2)
                self.assertFalse((w/"refilled").exists())
                d.empty(initial)
                d.commit(initial,proof)
                self.assertEqual(data(d.root/"retired.json")["log_sha"],sha(log))
                self.assertTrue(leases.live(d.parent))
        finally:
            if proc.poll() is None:proc.kill()
            proc.wait(timeout=3)
            if "d" in locals():d.finish_watch()
        self.assertFalse((w/"refilled").exists())
