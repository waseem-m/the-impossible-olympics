"""Disposable generic HPO pause and resume evidence tests. No ML imports."""
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

from . import recovery as r
from .safety import Hold, atomic, data, digest, encode, sha


class Recovery(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.log = self.work / r.LOG
        self.root = self.work / r.BASE
        registration = self.root / "registration.json"
        atomic(registration, dict(windows={"running": [4, 12]}, panels={"dev": [82]}))
        rev = None
        for name in ("wide-recovery", "report-recovery", "deadline-extension", "storage-reserve"):
            atomic(self.root / (name + ".json"), dict(previous_revision=rev, revision=name,
                   cutoff=r.WINDOW_END, registration_sha=sha(registration)))
            rev = name
        cfg = dict(lanes=2, steps=2)
        block = dict(id="first", family="running", methods=["T5"], seeds=[71, 72],
                     recipes={"base": cfg}, end=12)
        atomic(self.root / "queue.json", dict(blocks=[block], admitted=["first"], nominations={}))
        self.job = dict(family="running", method="T5", cfg=cfg, seed=71, parent=None)
        self.name = "running-T5-71-" + digest(cfg)[:14]
        self.run = self.root / "runs" / self.name
        atomic(self.run / "job.json", self.job)
        atomic(self.run / "init.json", {"actor": "initial"})
        atomic(self.run / "updates.jsonl", b'{"age":4}' + b"\n" + b'{"age":8}' + b"\n")
        self.packet = dict.fromkeys(sorted(r.REQUIRED), 1)
        self.packet.update(age=8, job_sha=digest(self.job), updates=20)
        self.latest = self.run / "state-rolling-1.pt"
        self.save_packet()
        atomic(self.run / "state-rolling-0.json", dict(age=4, sha="retired"))
        for label in ("state", "policy"):
            p = self.run / f"{label}-4.pt"
            atomic(p, b"weights")
            atomic(p.with_suffix(".json"), dict(age=4, commands=4, sha=sha(p)))
        key = "eval-" + self.name + "-dev-4"
        atomic(self.root / "requests" / (key + ".json"), dict(weights=str(p), sha=sha(p),
               split="dev", family="running", cfg=cfg, parent=None))
        self.score = self.run / "dev-4.json"
        atomic(self.score, dict(rows=[dict(key=82, case=i, commands=1) for i in range(6)],
                                split="dev", weights=sha(p), commands=6))
        self.tasks = [f"fit-{self.name}-12", key]
        atomic(self.log, b"".join(encode(dict(task=k, exit=0, at="now", seconds=3)) + b"\n"
                                   for k in self.tasks))

    def save_packet(self):
        with zipfile.ZipFile(self.latest, "w") as archive:
            archive.writestr("archive/data.pkl", pickle.dumps(self.packet, protocol=2))
        atomic(self.latest.with_suffix(".json"), dict(age=8, sha=sha(self.latest)))
        atomic(self.run / "progress.json", dict(age=8, started_age=4, increment=4,
                                                packet_bytes=self.latest.stat().st_size))

    def test_parity_requires_an_accounted_slot_before_importing_ml(self):
        from .recovery_fixture import prove
        with self.assertRaises(Hold):
            prove(self.work, permit=lambda: False, compatibility={})

    def test_drain(self):
        self.assertTrue(r.verify_exits(self.work, 0, self.tasks))
        tail = r.log_offset(self.work)
        self.assertTrue(r.verify_exits(self.work, tail, []))
        for names in [[], self.tasks * 2, self.tasks[:1]]:
            with self.assertRaises(Hold):
                r.verify_exits(self.work, 0, names)
        with self.assertRaises(Hold):
            r.verify_exits(self.work, tail, self.tasks)
        for extra in [encode({"task": "f", "exit": 1}) + b"\n", b"{"]:
            atomic(self.log, self.log.read_bytes()[:tail] + extra)
            with self.assertRaises(Hold):
                r.verify_exits(self.work, tail, ["f"])

    def test_final_inventory_and_resume_window(self):
        frozen = r.snapshot(self.work)
        self.assertTrue(r.verify(self.work, frozen))
        self.assertEqual(len(frozen["unstarted"]), 1)
        self.assertEqual(frozen["careers"][self.name]["retired_sidecars"], ["state-rolling-0.json"])
        window = dict(opens=r.AFTER_PRESENTATION, closes=r.AFTER_PRESENTATION + 100)
        with patch.object(r.time, "time", return_value=r.WINDOW_END) as clock:
            with self.assertRaises(Hold):
                r.arm(self.work, frozen, approved_digest=digest(frozen), **window)
            clock.return_value = window["opens"]
            with self.assertRaises(Hold):
                r.arm(self.work, frozen, approved_digest="wrong", **window)
            restore = r.arm(self.work, frozen, approved_digest=digest(frozen), **window)
            self.assertEqual(restore(self.run), (8, self.latest))
            with self.assertRaises(Hold):
                restore(self.run.parent / frozen["unstarted"][0])
            clock.return_value = window["closes"]
            with self.assertRaises(Hold):
                restore(self.run)
            clock.return_value = window["opens"]
            atomic(self.latest, b"bad")
            with self.assertRaises(Hold):
                restore(self.run)

    def test_no_regression_or_zero_restart(self):
        for target in [self.latest, self.run / "job.json", self.run / "progress.json",
                       self.run / "updates.jsonl", self.score, self.run / "policy-4.pt"]:
            body = target.read_bytes()
            target.unlink()
            with self.assertRaises(Hold):
                r.snapshot(self.work)
            atomic(target, body)
        atomic(self.run / "job.json", dict(self.job, seed=72))
        with self.assertRaises(Hold):
            r.snapshot(self.work)

    def test_packet_binding_even_if_rehashed(self):
        original = self.packet.copy()
        for field, value in [("age", 4), ("job_sha", "other"), ("updates", 0),
                             ("torch", None), ("optimizer", None), ("lanes", None)]:
            self.packet = original.copy()
            if value is None:
                self.packet.pop(field)
            else:
                self.packet[field] = value
            self.save_packet()
            with self.assertRaises(Hold):
                r.snapshot(self.work)

    def test_receipts_and_final_queue(self):
        frozen = r.snapshot(self.work)
        score = data(self.score)
        atomic(self.score, dict(score, weights="other"))
        with self.assertRaises(Hold):
            r.snapshot(self.work)
        atomic(self.score, dict(score, rows=score["rows"][:-1]))
        with self.assertRaises(Hold):
            r.snapshot(self.work)
        atomic(self.score, score)
        queue = self.root / "queue.json"
        atomic(queue, dict(data(queue), failed={"x": 2}))
        with self.assertRaises(Hold):
            r.verify(self.work, frozen)
