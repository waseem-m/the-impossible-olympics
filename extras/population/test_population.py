"""Run with ./go -m unittest population.test_population population.test_capacity."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import inventory, scoring, server
from . import store as s
from .evidence import metric


class Rules(unittest.TestCase):
    def test_courses(self):
        for body, sport, d, cap, bars in (
            ("biped", "running", 50, 40, 0),
            ("cat", "running", 110, 40, 0),
            ("biped", "hurdles", 24, 12, 3),
            ("cat", "hurdles", 80, 30, 7),
        ):
            for rep in (1, 2):
                c = scoring.course(body, sport, rep, "hard")
                self.assertEqual((c["line"], c["cap"]), (d * rep, cap * rep))
                self.assertEqual(len(c.get("bars", [])), bars * rep)
                if not bars:
                    self.assertGreaterEqual(len(c["zones"]), 2 * rep)
        for edit in [[[1, 6, 1, 0.5], [4, 11, 2, 0.5]], [[2, 4, 1, 0.3]], [[2, 10, 3, 0.01]]]:
            with self.assertRaises(ValueError):
                scoring.course("biped", "running", 1, "ordinary", 0, edit)
        with self.assertRaises(ValueError):
            scoring.course("cat", "hurdles", 1, "ordinary", 3, [[3, 50]])
        with self.assertRaises(ValueError):
            scoring.course("biped", "running", 1, "ordinary", -2)

    def test_immutable_reset_and_witness(self):
        c = scoring.diagnostic(13.5)
        row = dict(
            layout=c["bars"],
            start="s",
            physics="p",
            finish=True,
            prefix=3,
            time=6.566,
            failure=None,
            metres=24,
            elapsed=6.566,
        )

        def jump(r, act, key, layout, *args, **kwargs):
            hash(layout)
            return dict(row, layout=layout)

        with (
            patch.object(scoring.sim, "load"),
            patch.object(scoring.sim, "jump", jump),
            patch.object(scoring, "witness", return_value=(row, [24, 24])),
            patch.object(scoring, "encode", side_effect=lambda r, c: r),
        ):
            result = scoring.simulate(dict(id="Fast", record=dict(body="biped"), course=c))
        self.assertEqual(result["archive"], [24, 24])

    def test_evidence(self):
        row = dict(
            key=0,
            tier="hard",
            distance=24,
            time=8,
            metres=24,
            physics=1,
            start=2,
            layout=[],
            finish=True,
        )
        fall = dict(row, finish=False, time=None, metres=3)
        a = metric([row] * 20 + [fall], [dict(row, time=10)] * 21)
        self.assertAlmostEqual(a["pace"], 0.25)
        self.assertEqual(a["joint"], 20)
        self.assertEqual(a["rate"], 20 / 21)
        self.assertIsNone(metric([row] * 19, [row] * 19)["pace"])
        self.assertIsNone(metric([fall], [row])["speed"])
        with self.assertRaises(ValueError):
            metric([row], [dict(row, key=42)])

    def test_pose_codec(self):
        # Endpoint reconstruction, including a fractional last frame and a long track.
        x = np.linspace(0, 0.031, 12)
        p = np.zeros((3, 1, 2, 2))
        p[:, 0, 0, 0] = x[[0, 10, 11]]
        p[:, 0, 1, 0] = p[:, 0, 0, 0] + 0.31701
        with patch.object(scoring, "axes", return_value=(p, np.array([0.1]), None, None)):
            a = scoring.encode(
                dict(qpos=x[:, None], dt=0.002, trajectory_x=x, elapsed=0.022), {"body": "biped"}
            )
        self.assertEqual(a["frames"], 3)
        self.assertLess(a["error_um"], 500)

    def test_capacity_panel_separation(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            with patch.object(s, "II", base), patch.object(s, "III", base):
                (base / "selection.json").write_text('{"selected":{"a":"one"},"nominees":{"a":"two"}}')
                self.assertFalse(inventory.selected())
                (base / "confirmation-lock.json").write_text('{"selection":"wrong"}')
                with self.assertRaises(AssertionError):
                    inventory.selected()


class Queue(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for k in ("LOCAL", "BULK"):
            ctx = patch.object(s, k, Path(tmp.name) / k)
            ctx.start()
            self.addCleanup(ctx.stop)
        s.init()

    def test_cache_cancel_retry(self):
        spec = dict(identity="one", course=dict(key=10))
        key = "custom-" + "a" * 18
        with s.db() as c:
            a = s.enqueue(c, key, spec, 3)
            self.assertEqual(s.enqueue(c, "keep", dict(spec, id="another"), 1), a)
            s.enqueue(c, key, dict(spec, identity="two"), 0)
        server.cancel(key)
        row = s.claim()
        self.assertEqual(row["id"], a)
        s.fail(row, "interruption")
        self.assertEqual(s.claim()["id"], a)
        s.commit(a, dict(result="ok"), 0.02)
        self.assertEqual(json.loads(server.stream([a])), [{"result": "ok"}])
        self.assertIsNone(s.claim())
        with self.assertRaises(ValueError):
            server.cancel("width1ordinary")
        with self.assertRaises(ValueError):
            server.stream(["../proof"])
        s.pack(a).write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            server.stream([a])

    def test_job_recovery(self):
        with s.db() as c:
            s.enqueue(c, "field", dict(identity="one", course={}), 1)
        first = s.claim()
        with s.db() as c:
            c.execute("UPDATE jobs SET started=0")
        self.assertEqual(s.claim()["id"], first["id"])
        self.assertIsNone(s.claim())
