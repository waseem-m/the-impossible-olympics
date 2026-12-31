"""Exercise deployment boundaries on private copies with no real unit mutation."""
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest

from . import activation, arena, dispatch, handover, leases, qualification, scoring
from .safety import LOCAL, VERSION, Hold, atomic, data, digest, sha


class RetirementTests(unittest.TestCase):
    def setUp(self):
        self.w=Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.root=leases.directory(self.w)
        self.local=self.w/LOCAL
        self.gates=self.local/"r41"
        atomic(self.gates/"active.json",{"test":True})
        self.build=sha(self.gates/"active.json")
        results={f"G{n}":{"test":"verified"} for n in range(1,11)}
        permit=digest([self.build,results])
        self.status=dict(at=time.time(),matrix="matrix",delivery=permit,science="science",
                         passed=list(results),pending=[])
        atomic(self.gates/"delivery.json",dict(build=self.build,permit=permit,results=results))
        atomic(self.gates/"status41.json",self.status)
        self.package=self.local/VERSION/"reports/verification.json"
        atomic(self.package,dict(verified=True))
        self.proof=sha(self.package)
        atomic(self.local/"release-authority.json",dict(build=self.build,proof=self.proof))
        path=self.local/"receipts"/(hashlib.sha256(b"review/package").hexdigest()+".json")
        atomic(path,dict(token="test",task="review/package",result=dict(verified=self.proof)))
        self.db=self.enterContext(closing(sqlite3.connect(self.local/"work.sqlite",isolation_level=None)))
        self.db.execute("CREATE TABLE r41_permit(k,science,matrix,delivery)")
        self.db.execute("INSERT INTO r41_permit VALUES(1,'science','matrix',?)",(permit,))
        self.db.execute("CREATE TABLE task(id,token,status,receipt)")
        self.db.execute("INSERT INTO task VALUES('review/package','test','done',?)",(sha(path),))

    def test_release_denies_stale_revoked_and_wrong_package(self):
        self.assertEqual(handover.release(self.w)["proof"],self.proof)
        for change in (dict(at=0),dict(pending=["G10"]),dict(failure="x"),dict(matrix=None),
                       dict(delivery="other"),dict(passed=self.status["passed"][:-1])):
            atomic(self.gates/"status41.json",dict(self.status,**change))
            with self.assertRaises(Hold):handover.release(self.w)
        atomic(self.gates/"status41.json",self.status)
        self.db.execute("UPDATE r41_permit SET matrix=NULL")
        with self.assertRaises(Hold):handover.release(self.w)
        self.db.execute("UPDATE r41_permit SET matrix='matrix'")
        atomic(self.package,dict(verified=False))
        with self.assertRaises(Hold):handover.release(self.w)

    def test_restricted_authorization_sequence(self):
        atomic(self.root/"retired.json",dict(legacy=None))
        atomic(self.root/"archive-verified.json",dict(receipts=3))
        token="f"*32
        binding=dict(registration=scoring.REGISTRATION,permission=[self.build,"science"])
        pilot=dict(gate="pilot",passed=True,compatibility=digest(binding),checks=120,
                   actual_simulator=True,completed_cohorts=4,events=4,generic_starts=0,skips=0,
                   both_lengths=True,roster="1"*64,namespace="2"*64)
        now=time.time()
        cert=dict(at=now,expires=now+300,token=token,tests="tests",binding=binding,
                  retirement=sha(self.root/"retired.json"),release=handover.release(self.w),
                  inventory=sha(self.root/"archive-verified.json"),pilot=pilot)
        pool=SimpleNamespace(owner=leases.identity(os.getpid()),epoch="epoch")
        worker=[9999999,"old","boot"]
        proc=SimpleNamespace(pid=worker[0])

        def reap(key,proposal):
            atomic(self.root/"verifier.json",dict(token=key,worker=worker,owner=pool.owner,epoch=pool.epoch,at=now))
            atomic(qualification.attempt(self.root,key)/"proposal.json",proposal)
            return qualification.record_exit(self.root,(proc,key,worker,now-1),pool,0)

        with patch.object(qualification,"verified_tests",return_value="tests"), \
                patch.object(qualification,"scoring_stop",return_value=now+600):
            for i,changes in enumerate([dict(expires=now-1),dict(tests="other"),dict(inventory="missing"),
                            dict(retirement="old"),dict(pilot=dict(pilot,checks=119)),dict(token="a"*32)]):
                key=f"{i:032x}"
                reap(key,dict(dict(cert,token=key),**changes))
                with self.assertRaises(Hold):qualification.authorize(self.w,self.root)
                self.assertFalse((self.root/"approved.json").exists())
            self.assertTrue(reap(token,cert))
            qualification.authorize(self.w,self.root)
            self.assertEqual(data(self.root/"approved.json"),binding)
            self.assertFalse((self.root/"first-verified.json").exists())
            self.assertEqual(data(self.root/"transition.json")["phase"],"trial-authorized")

    def test_retry_is_distinct_from_rollback(self):
        pop=arena.folders(self.w)[1]
        self.root.mkdir(parents=True)
        pop.mkdir()
        atomic(pop/"enabled",(str(arena.END)+"\n").encode())
        with closing(sqlite3.connect(pop/"board.sqlite")) as board:
            board.execute("CREATE TABLE jobs(status)")
        now=arena.RETURN_BY-3600
        arena.hold(self.w,now,True)
        for i in range(3):
            qualification.retry(self.root,"transient",now+i)
            self.assertFalse(arena.tick(self.w,now+i))
        qualification.retry(self.root,"terminal",now+3)
        self.assertTrue(arena.tick(self.w,now+3))
        self.assertTrue((pop/"enabled").exists())
        self.assertFalse((self.root/"approved.json").exists())

    def test_natural_reboot_no_generic_entry(self):
        from . import boot_v2
        for mark in ("","retired.json","terminal.json"):
            if mark:atomic(self.root/mark,b"malformed")
            with patch.object(boot_v2,"__file__",str(self.w/"feature/extras/presentation_evidence/boot_v2.py")), \
                    patch.object(sys,"path",list(sys.path)),patch.object(dispatch,"serve") as serve, \
                    patch.object(os,"execv",side_effect=AssertionError("Legacy restart")):
                boot_v2.main()
                serve.assert_called_once_with(self.w)

    def test_exact_script_import_precedence(self):
        # Run each real script's bootstrap without entering any campaign code.
        here=Path(__file__).resolve().parent
        base=self.w/"pinned"
        atomic(base/"arena.py",b"raise AssertionError('inspection imported simulator')\n")
        for entry in ("boot_v2.py","qualification.py","worker_v2.py","endpoint_worker.py"):
            script=here/entry
            subprocess.run([sys.executable,"-B","-c", """
import sys, runpy, importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from presentation_evidence import dispatch
from presentation_evidence.safety import Hold
p=Path(sys.argv[1])
sys.path[:1]=[str(p.parent),sys.argv[2]]
with patch.object(dispatch,'serve'):
    try: runpy.run_path(str(p),run_name="__main__")
    except Hold: pass
assert Path(importlib.util.find_spec('arena').origin)==Path(sys.argv[2])/'arena.py'
""",str(script),str(base)],cwd=here.parent,check=True)

    def test_lost_watcher_after_commit_keeps_parent_stopped(self):
        who=leases.identity(os.getpid())
        atomic(self.root/"drain.json",dict(parent=who))
        with patch.object(activation,"service_owner",return_value=who), \
                patch.object(activation,"stopped",return_value=True),patch.object(activation,"notify") as notify:
            activation.guard_exit(self.root,who,lambda:self.fail("unsafe transfer"))
            notify.assert_called_once_with(who,activation.signal.SIGSTOP)

    def test_exit_binding_and_lost_reap(self):
        pool=SimpleNamespace(owner=leases.identity(os.getpid()),epoch="launch")
        worker=[9999999,"old","boot"]
        proc=SimpleNamespace(pid=worker[0])
        now=time.time()
        path=self.root/"verifier.json"
        for i,(rc,changes) in enumerate([(-9,{}),(0,dict(epoch="other")),(0,dict(worker=[1,"new","boot"])),
                                         (0,dict(owner=worker)),(0,{})]):
            key=f"{i:032x}"
            slot=dict(token=key,worker=worker,owner=pool.owner,epoch=pool.epoch,at=now)
            atomic(path,dict(slot,**changes))
            folder=qualification.attempt(self.root,key)
            proposal=dict(at=now,token=key)
            atomic(folder/"proposal.json",proposal)
            # The dead process is insufficient when the parent never observed the exit.
            self.assertFalse(qualification.successful(self.root))
            child=(proc,key,worker,now-1)
            ok=qualification.record_exit(self.root,child,pool,rc)
            self.assertEqual(ok,rc==0 and not changes)
            self.assertEqual(qualification.successful(self.root),ok)
            with self.assertRaises(Hold):
                qualification.record_exit(self.root,child,pool,0)
        # The last attempt was reaped successfully. Recovery can read it back
        # without a live owner, but no other grant or proposal may reuse it.
        atomic(path,dict(slot,epoch="different"))
        with self.assertRaises(Hold):qualification.successful(self.root)
        atomic(path,slot)
        atomic(folder/"proposal.json",dict(proposal,at=now-1))
        with self.assertRaises(Hold):qualification.successful(self.root)
        atomic(folder/"proposal.json",proposal)
        self.assertTrue(qualification.successful(self.root))
