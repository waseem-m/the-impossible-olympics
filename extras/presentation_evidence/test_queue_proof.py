"""Disposable handover evidence. No campaign imports, jobs or live queue writes."""
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from . import queue_proof as proof, recovery
from .safety import Hold, atomic, data, digest, sha


def publish(path, obj):
    """Mirror tier1.common.save without importing the scientific dependencies."""
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".writing-", delete=False) as f:
        f.write((json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def fixture(directory):
    q = Path(directory) / "queue.json"
    q.parent.mkdir(parents=True, exist_ok=True)
    b = dict(id="one", family="running", end=4, methods=["T5"], seeds=[71],
             recipes={"base": {"steps": 2, "lanes": 2}})
    publish(q.with_name("registration.json"), dict(initial=[b], probes=[], windows={"running": [4]}))
    publish(q, dict(blocks=[b], admitted=["one"], failed={}, nominations={}, packages=[],
                    last_followup=None, seals={}, stress_scheduled=[]))
    return q


class QueueSave(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.path = fixture(self.work)

    def watch(self, path=None):
        proof_instance = proof.QueueProof(path or self.path)
        self.addCleanup(proof_instance.close)
        return proof_instance

    def both(self, q):
        original = sha(q)
        state = data(q)
        watch = self.watch(q)
        publish(q, state)
        publish(q, state)
        report = watch.verify()
        self.assertEqual(report["queue_sha"], original)
        self.assertEqual(report["initial_sha"], original)
        self.assertEqual(len(report["replacements"]), 2)
        self.assertEqual(report["proof"], "live")
        with self.assertRaises(Hold):
            watch.verify()
        self.assertEqual(proof.stable_queue(q)["proof"], "static")

    def test_identical_rewrites(self):
        self.both(self.path)

    @unittest.skipUnless(os.path.ismount("/mnt/shared") and os.access("/mnt/shared", os.W_OK),
                         "Requires writable shared storage")
    def test_disposable_shared_filesystem(self):
        with tempfile.TemporaryDirectory(dir="/mnt/shared", prefix=".queue-test-") as temp:
            self.both(fixture(temp))

    def test_same_inode_and_contents_after_two_renames(self):
        # Force inode reuse deterministically on Linux even with a filesystem
        # allocator that would normally defer reuse. The held link is disposable.
        link = self.work/"saved"
        os.link(self.path, link)
        before = self.path.stat()
        watch = self.watch()
        publish(self.path, data(self.path))
        os.link(link, self.work/".writing-reused")
        (self.work/".writing-reused").write_bytes(self.path.read_bytes())
        os.replace(self.work/".writing-reused", self.path)
        self.assertEqual(before.st_ino, self.path.stat().st_ino)
        self.assertEqual(watch.verify()["queue_sha"], sha(self.path))

    def test_validation_allowed_to_add_but_not_change_nomination(self):
        q = data(self.path)
        watch = self.watch()
        publish(self.path, q)
        name = "running-T5-71-" + digest(q["blocks"][0]["recipes"]["base"])[:14]
        q["nominations"]["physics-main"] = dict(block="one", family="running", seed=71, recipe="base",
                                              run=name, passes=True, ages=[4], method="T5")
        publish(self.path, q)
        self.assertEqual(watch.verify()["nominated"], 1)
        for key in ("seed", "block", "run", "ages", "score"):
            with self.subTest(key=key):
                publish(self.path, q)
                watch = self.watch()
                publish(self.path, q)
                wrong = data(self.path)
                wrong["nominations"]["physics-main"][key] = "invalid"
                publish(self.path, wrong)
                with self.assertRaises(Hold):
                    watch.verify()

    def test_missing_extra_in_place_or_unrelated_saves(self):
        for n in (0, 1, 3):
            watch = self.watch()
            for _ in range(n):
                publish(self.path, data(self.path))
            publish(self.work/"other.json", {})
            with self.assertRaises(Hold):
                watch.verify()
        watch = self.watch()
        publish(self.path, data(self.path))
        self.path.write_bytes(self.path.read_bytes())
        with self.assertRaises(Hold):
            watch.verify()

    def test_malformed_or_non_writer_data(self):
        for content in (b"{", b'{"blocks":[]}', self.path.read_bytes()[:-1]):
            self.path.write_bytes(content)
            with self.assertRaises(Hold):
                proof.stable_queue(self.path)
        fixture(self.work)
        watch = self.watch()
        publish(self.path, data(self.path))
        atomic(self.path, self.path.read_bytes())  # incorrect temp prefix
        with self.assertRaises(Hold):
            watch.verify()

    def test_corrupt_replacement_or_registration_changes(self):
        for field, changed in (("failed", {"foo": 1}), ("admitted", []), ("admitted", ["unknown"]),
                               ("blocks", []), ("packages", ["new"]), ("registration", "changed")):
            with self.subTest(field=field):
                q = fixture(self.work)
                watch = self.watch()
                doc = data(q)
                publish(q, doc)
                if field == "registration":
                    reg = q.with_name("registration.json")
                    publish(reg, dict(data(reg), extra=changed))
                else:
                    doc[field] = changed
                publish(q, doc)
                with self.assertRaises(Hold):
                    watch.verify()

    def test_watch_loss_is_not_a_save(self):
        for flags in (0x4000, 0x8000, 0x400):
            with patch.object(os, "read", return_value=struct.pack("iIII", 1, flags, 0, 0)):
                with self.assertRaises(Hold):
                    next(proof._events(1))
        with self.assertRaises(Hold):
            proof._replacements([(proof._CREATE, 0, b".writing-abc"),
                                 (proof._MODIFY, 0, b".writing-abc"),
                                 (proof._CLOSE_WRITE, 0, b".writing-abc"),
                                 (proof._FROM, 1, b".writing-abc"), (proof._TO, 2, b"queue.json")])

    def test_nonempty_member_metadata_and_exit_failures(self):
        for names in (["fit-a"], ["eval-b"], ["fit-a", "eval-b"]):
            members = {name: dict(identity=[100+i, 0]) for i, name in enumerate(names)}
            log = self.work/recovery.LOG
            prefix = b'{"previous":true}\n'
            rows = [(json.dumps(dict(task=k, exit=0, seconds=1, at="ok"))+"\n").encode() for k in names]
            atomic(log, prefix+b"".join(rows))
            self.assertTrue(recovery.verify_exits(self.work, len(prefix), members))
            for bad in (rows[:-1], rows+[rows[0]], rows+[b"{"]):
                atomic(log, prefix+b"".join(bad))
                with self.assertRaises(Hold):
                    recovery.verify_exits(self.work, len(prefix), members)
