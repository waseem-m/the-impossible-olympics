"""Small disposable HPO campaigns. No production simulation or checkpoint reads."""
import unittest
from unittest.mock import patch

from . import retirement_audit as ra
from . import test_recovery as fixtures
from .safety import Hold, atomic, data, digest, encode, sha


class RetirementAudit(unittest.TestCase):
    def setUp(self):
        c = fixtures.Recovery()
        self.addCleanup(c.doCleanups)
        c.setUp()
        self.c = c
        self.out = c.work / "private"
        deleted = c.run / "state-rolling-0.pt"
        kept = c.run / "state-4.pt"
        item = dict(category="superseded HPO rolling recovery", path=str(deleted),
                    age=4, ident=c.name, sha256="retired", retained=str(kept),
                    retained_sha=sha(kept), retained_age=4)
        path = c.work / ra.CLEANUP
        atomic(path, encode(item) + b"\n")
        controls = {n: sha(c.root / (n+".json")) for n in ra.PROVENANCE}
        p = patch.multiple(ra, LOG_PREFIX=c.log.stat().st_size, LOG_SHA=sha(c.log),
                           CLEANUP_SHA=sha(path), PROVENANCE_SHA=digest(controls),
                           HISTORICAL_GAPS=digest({}))
        p.start()
        self.addCleanup(p.stop)

    def run_audit(self):
        return ra.audit(self.c.work, self.out, permit=lambda: True)

    def test_read_only_inventory_and_identical_retries(self):
        c = self.c
        before = {p: sha(p) for p in c.root.rglob("*") if p.is_file()}
        result = self.run_audit()
        self.assertEqual(self.run_audit(), result)
        self.assertEqual((result["careers"], result["receipts"]), (1, 1))
        self.assertEqual(result["manifest_sha"], sha(self.out / "manifest.json"))
        snapshot = data(self.out / "manifest.json")
        self.assertEqual(snapshot["careers"][c.name]["age"], 8)
        self.assertEqual(snapshot["careers"][c.name]["sha"], sha(c.latest))
        self.assertEqual((self.out / c.log.name).read_bytes(), c.log.read_bytes())
        self.assertEqual(before, {p:sha(p) for p in c.root.rglob("*") if p.is_file()})
        atomic(self.out / "queue.json", b"earlier evidence")
        with self.assertRaisesRegex(Hold, "Conflicting"):
            self.run_audit()
        self.assertEqual((self.out / "queue.json").read_bytes(), b"earlier evidence")

    def test_provenance_checkpoint_receipt_and_log_guards(self):
        c = self.c
        for target in (c.root / "storage-reserve.json", c.log, c.latest, c.score,
                       c.run / "updates.jsonl", c.work / ra.CLEANUP):
            body = target.read_bytes()
            atomic(target, b"{}\n")
            with self.subTest(target=target), self.assertRaises(Hold):
                self.run_audit()
            atomic(target, body)
        self.assertFalse((self.out / "manifest.json").exists())

    def test_missing_rolling_slot_needs_provenance(self):
        c = self.c
        atomic(c.run / "state-rolling-0.json", dict(age=4, sha="undocumented"))
        with self.assertRaisesRegex(Hold, "Undocumented"):
            self.run_audit()

    def test_only_exact_historical_log_gap_allowed(self):
        c = self.c
        task = c.tasks[1]
        request = c.root / "requests" / (task + ".json")
        pin = digest({task: [sha(request), sha(c.score)]})
        atomic(c.log, c.log.read_bytes().splitlines()[0] + b"\n")
        with patch.multiple(ra, LOG_SHA=sha(c.log), LOG_PREFIX=c.log.stat().st_size):
            with self.assertRaisesRegex(Hold, "log gap"):
                self.run_audit()
            with patch.object(ra, "HISTORICAL_GAPS", pin):
                self.assertEqual(self.run_audit()["unlogged_historical_receipts"], [task])
                atomic(c.score, dict(data(c.score), seconds=17))
                with self.assertRaisesRegex(Hold, "log gap"):
                    self.run_audit()

    def test_duplicate_exit_and_mid_audit_mutation(self):
        c = self.c
        original = c.log.read_bytes()
        atomic(c.log, original + original.splitlines()[1] + b"\n")
        with self.assertRaisesRegex(Hold, "Duplicate"):
            self.run_audit()
        atomic(c.log, original)
        validate = ra._log_checks

        def changed(*a):
            result = validate(*a)
            atomic(c.run / "job.json", {})
            return result

        with patch.object(ra, "_log_checks", changed), self.assertRaisesRegex(Hold, "changed"):
            self.run_audit()
        self.assertFalse((self.out / "manifest.json").exists())

    def test_revocation_during_archive_hash_and_manifest_commit(self):
        # A single checkpoint may outlast a grant. Simulate a slow read without sleeping.
        c=self.c
        blob=c.run/"updates.jsonl"
        original=blob.read_bytes()
        atomic(blob,b"x"*(5<<20))
        with patch.object(ra.time,"monotonic",side_effect=[0.,.5,1.1]), \
                self.assertRaisesRegex(Hold,"lease revoked"):
            ra._hash(blob,ra._guard(iter([True,False]).__next__))
        atomic(blob,original)

        # Revoke while fsyncing the manifest, after the last inventory sweep.
        fsync=ra.os.fsync
        revoked=False
        def revoke(fd):
            nonlocal revoked
            fsync(fd)
            if (self.out/c.log.name).exists():
                revoked=True
        with patch.object(ra.os,"fsync",revoke),self.assertRaisesRegex(Hold,"lease revoked"):
            ra.audit(c.work,self.out,permit=lambda:not revoked)
        self.assertFalse((self.out/"manifest.json").exists())
        self.assertEqual(self.run_audit()["manifest_sha"],sha(self.out/"manifest.json"))

    def test_archive_proof_requires_current_permission(self):
        from . import qualification as q
        c=self.c
        retired=dict(log_sha=sha(c.log),persistence=dict(proof="live",
                     queue_sha=sha(c.root/"queue.json"),registration_sha=sha(c.root/"registration.json")))
        manifest=self.out/"archive/manifest.json"
        with self.assertRaisesRegex(Hold,"proof revoked"):
            q.inventory(c.work,self.out,retired,permit=lambda:not manifest.exists())
        self.assertTrue(manifest.exists())
        self.assertFalse((self.out/"archive-verified.json").exists())
        # Refuse a veto during the final file flush too, even with a valid manifest.
        with patch.object(ra.os,"fsync",wraps=ra.os.fsync) as fsync, self.assertRaises(Hold):
            ra.commit_proof(self.out/"archive-verified.json",{},permit=lambda:not fsync.called)
        self.assertFalse((self.out/"archive-verified.json").exists())
        valid=q.inventory(c.work,self.out,retired,permit=lambda:True)
        self.assertEqual(valid,sha(self.out/"archive-verified.json"))
        with self.assertRaises(Hold):
            q.inventory(c.work,self.out,retired,permit=lambda:False)
        self.assertEqual(valid,sha(self.out/"archive-verified.json"))
