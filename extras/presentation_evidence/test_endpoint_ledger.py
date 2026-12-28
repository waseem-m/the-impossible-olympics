"""Diagnostic ledger tests. All inputs, identities and scores are disposable."""
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
import uuid

from . import endpoint_ledger as el
from .safety import Hold, atomic, digest, require, sha


class Grant:
    def __init__(self, trial, released=()):
        self.trial = trial
        self.token = uuid.uuid4().hex
        self.who = [777, self.token, "boot"]
        self.exited = released
        self.revoked = False

    def validate(self):
        require(not self.revoked, "Revoked")

    def released(self, token, who):
        return (token, who) in self.exited


def validate(row, case):
    require(row == dict(case, finish=True), "Foreign race")


def check():
    return True


class EndpointLedger(unittest.TestCase):
    def setUp(self):
        base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.root = base/"rl-presentation-local"/el.VERSION
        self.spec = dict(version=el.VERSION, groups=[[el.TRIAL],["second"]],
                         participants={el.TRIAL:{}, "second":{}},
                         scenarios={str(n):[dict(key=i,distance=n) for i in range(16)]
                                    for n in (24,48)})
        self.seal = el.initialize(self.root,self.spec)
        self.calls = []
        self.a = Grant(True)
        self.b = Grant(False)

    def judge(self, athlete, distance):
        def race(case):
            self.calls.append((athlete,distance,case["key"]))
            return dict(case,finish=True)
        return race

    def one(self, lease, judge=None):
        return el.run_one(self.root,self.spec,lease,judge or self.judge,validate)

    def state(self):
        return el.state(self.root,self.spec)

    def sql(self, statement):
        with sqlite3.connect(self.root/"work.sqlite") as conn:
            conn.execute(statement)
        conn.close()

    def test_trial_scope_and_group_barriers(self):
        self.assertFalse(self.one(self.b))
        self.assertTrue(self.one(self.a))
        self.assertEqual(self.calls,[(el.TRIAL,24,i) for i in range(16)])
        self.assertFalse(self.one(self.a))
        trial = el.verify_trial(self.root,self.spec,validate,check)
        self.assertEqual(self.state()["trial_token"],self.a.token)
        self.assertEqual(self.state()["trial_worker"],self.a.who)
        with self.assertRaises(Hold):
            el.read_group(self.root,self.spec,0,validate,check)
        with self.assertRaises(Hold):
            el.acknowledge(self.root,self.spec,0,"a"*64,check)
        for i in (0,1):
            if i:
                self.assertTrue(self.one(self.b))
            self.assertTrue(self.one(self.b))
            self.assertFalse(self.one(self.b))
            self.assertTrue(self.state()["report"])
            results = el.read_group(self.root,self.spec,i,validate,check)
            self.assertEqual(len(results),i+1)
            self.assertEqual(len(results[el.TRIAL][48]),16)
            def revoke():
                raise Hold("No report permission")
            with self.assertRaises(Hold):
                el.acknowledge(self.root,self.spec,i,digest(results),revoke)
            self.assertTrue(self.state()["report"])
            for _ in range(2):
                el.acknowledge(self.root,self.spec,i,digest(results),check)
            with self.assertRaises(Hold):
                el.acknowledge(self.root,self.spec,i,"a"*64,check)
        self.assertTrue(self.state()["complete"])
        self.assertEqual(self.state()["done"],4)
        self.assertEqual(len(set(self.calls)),64)
        self.assertEqual(el.verify_trial(self.root,self.spec,validate,check),trial)
        self.assertFalse(self.one(self.b))
        self.assertEqual(self.seal,el.initialize(self.root,self.spec))
        self.assertTrue(self.state()["complete"])

    def test_live_owner_blocks_recovery_and_prefix_survives(self):
        def interrupted(ident,n):
            race=self.judge(ident,n)
            def revoked(case):
                if len(self.calls) == 9:
                    self.a.revoked=True
                    self.a.validate()
                return race(case)
            return revoked
        with self.assertRaisesRegex(Hold,"Revoked"):
            self.one(self.a,interrupted)
        self.assertEqual(self.state()["active"],1)
        with sqlite3.connect(self.root/"work.sqlite") as conn:
            self.assertEqual(conn.execute("SELECT sum(errors) FROM batches").fetchone()[0],0)
        conn.close()
        new=Grant(True)
        self.assertFalse(self.one(new))
        self.assertEqual(len(self.calls),9)
        new.exited=[(self.a.token,self.a.who)]
        self.assertTrue(self.one(new))
        self.assertEqual(self.calls,[(el.TRIAL,24,i) for i in range(16)])
        self.assertEqual(self.state()["trial_token"],new.token)
        self.assertEqual(self.state()["failed"],0)
        self.assertTrue(el.verify_trial(self.root,self.spec,validate,check))

    def test_proof_interruption_resumes_without_repetition(self):
        publish=el._publish
        def revoked(path, content):
            publish(path,content)
            self.a.revoked=True
        with patch.object(el,"_publish",revoked),self.assertRaises(Hold):
            self.one(self.a)
        self.assertEqual(self.state()["done"],0)
        self.assertTrue(self.one(Grant(True,[(self.a.token,self.a.who)])))
        self.assertEqual(len(self.calls),16)
        packet=el.verify_trial(self.root,self.spec,validate,check)
        self.assertEqual(sha(self.root/"receipts"/(packet+".json")),packet)

    def test_recovery_rejects_tampered_registration_or_receipt(self):
        self.one(self.a)
        packet=el.verify_trial(self.root,self.spec,validate,check)
        path=self.root/"registration.json"
        atomic(path,dict(self.spec,version="other"))
        with self.assertRaises(Hold):
            self.one(self.b)
        atomic(path,self.spec)
        ledger_tag=self.root/"ledger-seal.json"
        saved=ledger_tag.read_bytes()
        atomic(ledger_tag,dict(batches=1,registration=self.seal))
        with self.assertRaises(Hold):self.state()
        atomic(ledger_tag,saved)
        self.b.stage="score-1"
        with self.assertRaisesRegex(Hold,"phase"):
            self.one(self.b)
        self.b.stage="score-0"
        atomic(self.root/"receipts"/(packet+".json"),{})
        with self.assertRaisesRegex(Hold,"Unverified diagnostic receipt"):
            el.verify_trial(self.root,self.spec,validate,check)
        self.sql("UPDATE batches SET offset=16 WHERE id=1")
        with self.assertRaises(Hold):
            self.one(self.b)
        with self.assertRaises(Hold):
            el.initialize(self.root,self.spec)
        self.assertEqual(len(self.calls),16)

    def test_interrupted_prefix_cannot_change_identity(self):
        with patch.object(el,"_publish",side_effect=OSError("injected")),self.assertRaises(OSError):
            self.one(self.a)
        self.sql("UPDATE batches SET checksum='corrupt' WHERE id=0")
        with self.assertRaisesRegex(Hold,"prefix"):
            self.one(Grant(True,[(self.a.token,self.a.who)]))
        self.assertEqual(len(self.calls),16)

    def test_stale_owner_cannot_publish(self):
        def competing(ident,n):
            def expire(case):
                self.sql("UPDATE batches SET owner=NULL WHERE id=0")
                return dict(case,finish=True)
            return expire
        with self.assertRaisesRegex(Hold,"owner"):
            self.one(self.a,competing)
        self.assertEqual(self.state()["done"],0)

    def test_bounded_hard_errors_require_release(self):
        exited=[]
        def broken(ident,n):
            raise RuntimeError("failed simulator")
        for _ in range(el.LIMIT):
            lease=Grant(True,exited)
            with self.assertRaisesRegex(RuntimeError,"failed simulator"):
                self.one(lease,broken)
            self.assertFalse(self.one(Grant(True)))
            exited.append((lease.token,lease.who))
        self.assertFalse(self.one(Grant(True,exited)))
        self.assertEqual(self.state()["failed"],1)

    def test_endpoint_wrapped_lock_codes_and_resume(self):
        exited=[]
        for code in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED, sqlite3.SQLITE_BUSY_SNAPSHOT,
                     sqlite3.SQLITE_LOCKED_SHAREDCACHE):
            grant=Grant(True,exited)
            def broken(ident,distance):
                race=self.judge(ident,distance)
                def attempt(case):
                    if case["key"]!=5:
                        return race(case)
                    try:
                        try:
                            error=sqlite3.OperationalError("arbitrary text")
                            error.sqlite_errorcode=code
                            raise error
                        except sqlite3.Error as err:
                            raise Hold("Evidence unavailable or invalid") from err
                    except Hold:
                        raise RuntimeError("implicit wrapper")
                return attempt
            with self.assertRaises(el.SchedulingHold):
                self.one(grant,broken)
            exited.append((grant.token,grant.who))
        with sqlite3.connect(self.root/"work.sqlite") as db:
            self.assertEqual(db.execute("SELECT sum(errors) FROM batches").fetchone(),(0,))
        db.close()
        self.assertTrue(self.one(Grant(True,exited)))
        self.assertEqual(self.calls,[(el.TRIAL,24,i) for i in range(16)])

    def test_endpoint_noncontention_stays_hard(self):
        unrelated=Hold("database is locked")
        unrelated.__context__=unrelated
        self.assertFalse(el.contention(unrelated))
        fake=RuntimeError("SQLITE_BUSY")
        fake.sqlite_errorcode=sqlite3.SQLITE_BUSY
        self.assertFalse(el.contention(fake))
        db_error=sqlite3.OperationalError("database is locked")
        self.assertFalse(el.contention(db_error))
        db_error.sqlite_errorcode=sqlite3.SQLITE_CORRUPT
        unrelated.__cause__=db_error
        self.assertFalse(el.contention(unrelated))
        def broken(*args):
            raise Hold("Evidence unavailable or invalid") from db_error
        with self.assertRaises(Hold) as caught:
            self.one(self.a,broken)
        self.assertNotIsInstance(caught.exception,el.SchedulingHold)
        with sqlite3.connect(self.root/"work.sqlite") as db:
            self.assertEqual(db.execute("SELECT sum(errors) FROM batches").fetchone(),(1,))
        db.close()

    def test_endpoint_transient_callback_preserves_hard_budget(self):
        # Inject one-shot holds without keeping the lease revoked.
        exhausted=[]
        for index in range(5):
            grant=Grant(True,exhausted)
            attempts=0
            def pending():
                nonlocal attempts
                attempts+=1
                if attempts==5:
                    raise Hold("Transient grant replacement")
            grant.validate=pending
            with self.assertRaises(el.SchedulingHold):
                self.one(grant)
            self.assertEqual(attempts,5)
            exhausted.append((grant.token,grant.who))
        with sqlite3.connect(self.root/"work.sqlite") as db:
            self.assertEqual(db.execute("SELECT sum(errors) FROM batches").fetchone(),(0,))
        db.close()
        self.assertFalse(self.calls)
        # A failed row check is still hard even though require() also uses Hold.
        for index in range(el.LIMIT):
            grant=Grant(True,exhausted)
            with self.assertRaisesRegex(Hold,"Foreign race") as invalid:
                self.one(grant,lambda *args:lambda case:dict(case,finish=False))
            self.assertNotIsInstance(invalid.exception,el.SchedulingHold)
            exhausted.append((grant.token,grant.who))
        self.assertEqual(self.state()["failed"],1)

    def test_registration_rejects_missing_queue_and_wrong_trial(self):
        with self.assertRaises(Hold):
            el.initialize(self.root,dict(self.spec,groups=[["second"],[el.TRIAL]]))
        with self.assertRaises(Hold):
            el.initialize(self.root,dict(self.spec,note="seal changed"))
        (self.root/"work.sqlite").unlink()
        with self.assertRaises(Hold):
            el.initialize(self.root,self.spec)

    def test_full_batch_grid_without_simulation(self):
        from .endpoint import GROUPS
        spec = dict(version=el.VERSION, groups=GROUPS,
                    participants={ident:{} for group in GROUPS for ident in group},
                    scenarios={str(d):[dict(key=k,distance=d) for k in range(176)] for d in (24,48)})
        root=self.root.parents[1]/"other"/"rl-presentation-local"/el.VERSION
        el.initialize(root,spec)
        snapshot=el.state(root,spec)
        self.assertEqual((snapshot["total"],snapshot["pending"],snapshot["done"]),(528,132,0))
