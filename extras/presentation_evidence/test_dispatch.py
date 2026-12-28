"""Private grants and real scoring transactions with disposable courses."""
from contextlib import closing, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import os
import sqlite3
import tempfile
import time
import unittest

from . import dispatch, leases, scoring, worker_v2, simulation_fixture
from .safety import LOCAL, Hold, atomic, data, sha
from .test_scoring import disposable

SPACE=60*leases.GIB


def signal(now):
    return dict(generic=0,generic_budget=0,at=now,healthy=True,visual=0,corrected=0,target=0,
                count=0,critic_requested=0,supplementary=0,
                usage=dict(memory=16*leases.GIB,temperature=64,projected=1,local=SPACE,shared=SPACE))


def ready(now):
    return dict(at=now,health=True,blocked=[],slower=dict(all=now),phase="mandatory studies verified")


class LeaseTests(unittest.TestCase):
    def setUp(self):
        self.work=Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.local=self.work/LOCAL
        self.root=leases.directory(self.work)
        self.seal=self.enterContext(disposable(self.work))
        self.permit=["build","permit"]
        self.now=time.time()
        atomic(self.local/"status.json",ready(self.now))
        atomic(self.local/"r41/status41.json",dict(at=self.now,science="permit"))
        self.enterContext(patch.object(leases,"_binding",return_value=self.permit))
        self.enterContext(patch.object(Path,"is_mount",return_value=True))
        self.enterContext(patch.object(leases.shutil,"disk_usage",return_value=SimpleNamespace(free=SPACE)))
        self.enterContext(patch("presentation_evidence.freeze.scoring_stop",return_value=self.now+1000))
        atomic(self.root/"approved.json",dict(test=True))
        self.pool=leases.Pool(self.work,self.seal,sha(self.root/"approved.json"))
        self.child=SimpleNamespace(pid=os.getpid(),poll=lambda:None)
        self.db=self.enterContext(closing(sqlite3.connect(self.root.parent/"supplement/work.sqlite")))

    def grant(self):
        self.pool.renew(1,self.permit,time.time(),lambda key:self.child)
        row=dispatch.grant_view(dict(signal(time.time()),pid=os.getpid()),self.pool.epoch,1)
        atomic(self.local/"grant.json",row)
        return leases.Lease(self.work,next(iter(self.pool.children)))

    def test_zero_generic_real_residual_and_revocations(self):
        worker=self.grant()
        self.assertTrue(scoring.run_one(self.work,worker))
        self.assertEqual(dispatch.remaining(self.work),2267)
        job=scoring.ResidualBatch(self.work,worker).claim()
        self.assertEqual(len(leases.stale_tokens(self.work)),1)
        worker_v2.recover_abandoned(self.work,worker)
        self.assertEqual(leases.stale_tokens(self.work),[job["token"]])
        with self.assertRaises(Hold):
            scoring.recover(self.work,worker,job["token"])
        for grant in (dict(generic=1),dict(generic_budget=1),dict(epoch="lost"),
                      dict(supplementary=2),dict(pid=-1),dict(at=time.time()-16)):
            old=data(self.local/"grant.json")
            atomic(self.local/"grant.json",dict(old,**grant))
            with self.assertRaises(Hold):
                worker.validate()
            atomic(self.local/"grant.json",old)
        for invalid in (None,("new","permit"),("build","revoked")):
            with patch.object(leases,"_binding",return_value=invalid),self.assertRaises(Hold):
                worker.validate()
        atomic(self.root/"protected-only",{})
        with self.assertRaises(Hold):
            worker.validate()
        self.assertEqual(dispatch.remaining(self.work),2267)

    def test_residual_dispatch_real_queue_and_recovery_without_generic_runner(self):
        # The protected allocator is the sole admission owner. No generic runner
        # initialization, queue mutation or standalone scheduler is available.
        fake=self.work/"group"
        atomic(fake/"cgroup.procs",str(os.getpid()).encode())
        atomic(self.work/"group-file",str(fake).encode())
        other=self.work/"population"
        (self.work/"rl-hpo-local").mkdir()
        starts=[]
        gate=SimpleNamespace(generic_cgroup=self.work/"group-file",lock=nullcontext,
                             demand=lambda:0, workers=lambda:len(starts))
        mod=SimpleNamespace(Gate=lambda w:gate,Board=lambda:None,LOCAL=self.local,
                            pop=SimpleNamespace(LOCAL=other),atomic=atomic)

        class Protected:
            requested = 0
            def __init__(self):
                raise AssertionError("legacy generic constructor called")
            def resources(self):
                pass
            def allocate(self, upstream):
                row=dict(signal(time.time()),target=self.requested,pid=os.getpid(),
                         generic=len(self.active),generic_budget=21-self.requested)
                for folder in (mod.LOCAL,other):
                    mod.atomic(folder/"grant.json",row)
                return self.requested

        def start(*args):
            starts.append(args[-1])
            return self.child

        mod.Campaign=Protected
        with patch.dict(os.environ,OLYMPICS_CAPACITY_DIR="fixture"), \
                patch.object(dispatch,"permitted",return_value=self.permit), \
                patch.object(dispatch,"launch",side_effect=start):
            ctl=dispatch.dispatcher(self.work,mod)
            self.addCleanup(ctl.lock.close)
            ctl.tick()
            self.assertEqual(len(starts),2)
            worker=leases.Lease(self.work,starts[0])
            self.assertTrue(scoring.run_one(self.work,worker))
            self.assertEqual(dispatch.remaining(self.work),2267)
            current=data(self.local/"grant.json")
            self.assertEqual(current,data(other/"grant.json"))
            self.assertEqual((current["generic"],current["generic_budget"],current["supplementary"]),(0,0,2))
            ctl.requested=21
            ctl.tick()
            self.assertEqual(len(ctl.active),2)
            with self.assertRaises(Hold):
                worker.validate()
            with patch.object(leases,"live",return_value=False):
                self.child.poll=lambda:75
                ctl.pool.reap(time.time())
            self.assertFalse(ctl.active)
            self.assertFalse((self.work/"rl-hpo-local/queue.json").exists())

    def test_dead_owner_and_stale_recovery(self):
        worker=self.grant()
        job=scoring.ResidualBatch(self.work,worker).claim()
        owner=self.root/"owners"/(job["token"]+".json")
        doc=data(owner)
        doc.update(lease="f"*32)
        atomic(owner,doc)
        with self.assertRaises(Hold):
            scoring.recover(self.work,worker,job["token"])
        doc.update(worker=[os.getpid(),"recycled","old-boot"])
        atomic(owner,doc)
        worker_v2.recover_abandoned(self.work,worker)
        self.assertFalse(leases.stale_tokens(self.work))
        self.assertFalse(scoring.recover(self.work,worker,job["token"]))
        self.assertEqual(scoring.ResidualBatch(self.work,worker).claim()["id"],job["id"])

    def test_budget_and_storage_boundaries(self):
        now=self.now
        base=signal(now)
        for correction in range(22):
            for viz in range(min(8,21-correction)+1):
                for upstream in range(22-correction-viz):
                    free=21-viz-upstream-correction
                    info=dict(base,visual=viz,critic_requested=upstream,corrected=correction)
                    self.assertLessEqual(dispatch.target(info,free,2268,now,ready(now),now+1),free)
                    with self.assertRaises(Hold):
                        dispatch.grant_view(info,"test",free+1)
        for shared,linux in [(25*leases.GIB,SPACE),(SPACE,21*leases.GIB)]:
            with self.assertRaises(Hold):
                leases.bounds(base,ready(now),now,now+1,shared,linux)
        for status in (dict(ready(now),at=now-601),dict(ready(now),blocked=["work"]),
                       dict(ready(now),phase="running",slower={"all":1798603201})):
            with self.assertRaises(Hold):
                leases.bounds(base,status,now,now+1,SPACE,SPACE)
        with self.assertRaises(Hold):
            leases.bounds(base,ready(now),now,now,SPACE,SPACE)
        with self.assertRaises(Hold):
            self.pool.renew(6,self.permit,now,None,protected=16)

    def test_stale_identity_and_bad_owner(self):
        worker=self.grant()
        file=self.root/"leases.json"
        doc=data(file)
        for k,v in (("at",self.now-20),("owner",None),("leases",{}),("registration","unknown"),
                    ("approval","mismatch"),("epoch","old"),("mode","draining")):
            atomic(file,dict(doc,**{k:v}))
            with self.assertRaises(Hold):
                worker.validate()

    def test_repeated_failures_disable_optional_only(self):
        for _ in range(3):
            self.pool.children["x"]=(SimpleNamespace(poll=lambda:1),None,True)
            self.pool.reap(time.time())
        self.assertTrue((self.root/"protected-only").exists())
        self.pool.renew(21,self.permit,self.now+70,lambda _:self.fail("unwanted job"))
        self.assertFalse(self.pool.children)
        self.assertFalse((self.local/"hold").exists())

    def test_private_pilot_excludes_registered_keys_and_withdrawal(self):
        with self.assertRaisesRegex(Hold,"capacity required"):
            simulation_fixture.prove(self.work,permit=lambda:False,compatibility={})
        doc=data(self.root.parent/"supplement/registration.json")
        self.assertEqual(dispatch.cohort_remaining(self.work),84)
        keys={c["key"] for c in doc["panel"]}
        proto=self.local/dispatch.VERSION/"protocol.json"
        atomic(proto,dict(semantics="synthetic",confirmation={"x":[[12345]]}))
        mock=dict(registration=self.seal,permission=self.permit)
        with patch.object(simulation_fixture,"science",return_value=tuple(self.permit)):
            with self.assertRaisesRegex(Hold,"withdrawn"):
                simulation_fixture.prove(self.work,permit=iter([True,False]).__next__,compatibility=mock)
            plan=simulation_fixture.prove(self.work,permit=lambda:True,compatibility=mock)
            self.assertEqual(plan["checks"],120)
        fresh=simulation_fixture.rehearsal_cases(self.work,doc)
        self.assertFalse({c["key"] for c in fresh}&keys)
        atomic(proto,dict(confirmation={"x":[[fresh[0]["key"]]]}))
        with self.assertRaises(Hold):
            simulation_fixture.rehearsal_cases(self.work,doc)
        self.assertEqual(dispatch.remaining(self.work),2268)

    def test_no_unregistered_protocol_translation(self):
        active=dict(path=str(self.work),semantics="unknown",files={})
        atomic(self.work/"correction/compatibility.json",{})
        with self.assertRaises(Hold):
            scoring.simulator_binding(self.work,"legacy",active)

    def test_real_sealed_binding_if_present(self):
        w=Path(__file__).resolve().parents[3]
        if not (w/LOCAL/"r41/active.json").exists():
            self.skipTest("Private registration required")
        raw=data(w/LOCAL/"r41/active.json")
        doc=data(w/"rl-presentation-local/supplement/registration.json")
        self.assertTrue(scoring.simulator_binding(w,doc["semantics"],raw))
        with self.assertRaises(Hold):
            scoring.simulator_binding(w,"forged",raw)
