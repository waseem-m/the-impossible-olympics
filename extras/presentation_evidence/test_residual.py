"""Exercise private computation while the official package is still outstanding."""
from pathlib import Path
import os
import tempfile
import time
import unittest
from unittest.mock import patch

from . import activation, dispatch, handover, leases, residual, test_dispatch, test_retirement
from .safety import LOCAL, VERSION, Hold, atomic, data, sha


class ResidualTests(unittest.TestCase):
    def setUp(self):
        self.w=Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.root=leases.directory(self.w)

    def test_live_permissions_before_package(self):
        case=test_retirement.RetirementTests()
        case.setUp()
        self.addCleanup(case.doCleanups)
        w=case.w
        root=case.root
        case.db.execute("UPDATE task SET status='ready', receipt=NULL")
        (case.local/"release-authority.json").unlink()
        atomic(w/"rl-distill-hpo-local/capacity/sd-finished",b"")
        atomic(root/"retired.json",dict(mode=residual.MODE))
        atomic(root/"transferred",dict(retired=sha(root/"retired.json")))
        self.assertEqual(residual.authority(w)["build"],case.build)
        with self.assertRaises(FileNotFoundError):
            handover.release(w)
        for marker in [case.local/"hold",root/"protected-only",root/"terminal.json"]:
            marker.touch()
            with self.assertRaises(Hold):
                residual.authority(w)
            marker.unlink()
        case.db.execute("UPDATE r41_permit SET delivery=NULL")
        with self.assertRaises(Hold):
            residual.authority(w)
        case.db.execute("UPDATE r41_permit SET delivery=?",(case.status["delivery"],))
        atomic(root/"transferred",dict(retired="wrong"))
        with self.assertRaises(Hold):
            residual.authority(w)

    def test_spare_slots_pre_yield_and_pressure(self):
        now=time.time()
        g=dict(test_dispatch.signal(now),target=6,corrected=6)
        def capacity(new,avail=15,reserve=0):
            return dispatch.target(dict(g,**new),avail,84,now,test_dispatch.ready(now),now+60,
                                   reserve=reserve)
        self.assertEqual(capacity({}),15)
        self.assertEqual(capacity(dict(target=19)),2)
        self.assertEqual(capacity(dict(target=21)),0)
        self.assertEqual(capacity(dict(visual=1)),0)
        self.assertEqual(capacity(dict(critic_requested=1)),0)
        self.assertEqual(capacity({},5),5)
        self.assertEqual(capacity({},15,6),9)
        with self.assertRaises(Hold):
            capacity(dict(generic_budget=1))
        with self.assertRaises(Hold):
            capacity(dict(supplementary=16))
        # Diagnostics stay serialized behind actual package release.
        self.assertEqual(dispatch.target(g,15,84,now,test_dispatch.ready(now),now+60),0)
        rows=[dict(kind="fit",id=f"fit/Fast-w256/{s}/25165824") for s in range(6)]
        self.assertEqual(residual.headroom(self.w,rows),6)
        for s in range(6):
            atomic(self.w/LOCAL/VERSION/"common/training/Fast-w256"/str(s)/"progress.json",
                   dict(age=25000000 if s<2 else 24000000))
        self.assertEqual(residual.headroom(self.w,rows),2)
        self.assertEqual(residual.headroom(self.w,[dict(kind="seal")]),21)

    def test_residual_trial_while_six_protected(self):
        case=test_dispatch.LeaseTests()
        case.setUp()
        self.addCleanup(case.doCleanups)
        case._progression(concurrent=True)

    def test_unverified_generations_cannot_transfer(self):
        owner=leases.identity(os.getpid())
        with patch.object(activation,"service_owner",return_value=owner), \
                patch.object(activation,"arguments",return_value=["python","unrelated"]), \
                patch.object(dispatch,"closed",return_value=(42,False,False)), \
                patch.object(activation,"ctl") as ctl:
            atomic(self.root/"residual-request.json",{})
            self.assertEqual(activation.monitor(activation.Service(self.w)),"mandatory work pending")
            self.assertFalse((self.root/"retired.json").exists())
            ctl.assert_not_called()

    def test_adoption_uses_actual_retirement_receipts(self):
        owner=leases.identity(os.getpid())
        original=[999999999,"old","boot"]
        old=self.root.parent/"stop-generic-20261229"
        proof=dict(proof="live",directory_synced=True,queue_sha="q",registration_sha="r")
        key="tests"
        matrix={"build":"verified"}
        atomic(old/"initial.json",dict(parent=original))
        ledger=self.w/activation.recovery.LOG
        atomic(ledger,b"exits")
        atomic(old/"queue-proof.json",dict(log_sha=sha(ledger),proof=proof))
        atomic(self.root/"residual-request.json",dict(mode=residual.MODE,tests=key,
               registration=activation.scoring.REGISTRATION,delivery=matrix))
        atomic(self.w/"rl-distill-hpo-local/capacity/sd-finished",b"")
        atomic(self.w/LOCAL/"grant.json",dict(test_dispatch.signal(time.time()),
               pid=owner[0],corrected=6,target=6,epoch="working"))
        with patch.object(activation,"service_owner",return_value=owner), \
                patch.object(activation,"arguments",return_value=["python",str(activation.BOOT)]), \
                patch.object(activation,"ctl",return_value=str(activation.BOOT)) as ctl, \
                patch.object(activation.queue_proof,"stable_queue",return_value=dict(proof,proof="static")), \
                patch.object(activation.Service,"verify_log") as verify, \
                patch.object(activation.Service,"finish_retired",return_value=True), \
                patch.object(dispatch,"visual_open",return_value=False), \
                patch.object(handover,"delivery",return_value=matrix), \
                patch.object(dispatch,"closed",side_effect=AssertionError("must not await closure")), \
                patch("presentation_evidence.qualification.verified_tests",return_value=key):
            svc=activation.Service(self.w)
            atomic(ledger,b"altered")
            with self.assertRaises(Hold):
                activation.monitor(svc)
            self.assertFalse((self.root/"retired.json").exists())
            atomic(ledger,b"exits")
            self.assertTrue(activation.monitor(svc))
            self.assertEqual(data(self.root/"retired.json")["legacy"],original)
            self.assertTrue(residual.concurrent(self.root))
            self.assertTrue(verify.called)
            self.assertTrue(all(call.args[0]=="show" for call in ctl.call_args_list))
