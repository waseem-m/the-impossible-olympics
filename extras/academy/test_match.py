"""Integration tests for classroom finals. Requires both Academy and Live Arena."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from academy.live_match import Card, COACHES, DEFAULT, FRESH, Final, catalog, verify
from academy.match_art import Field
from academy.projection import Students
from academy.exam import trial


class Match(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.roster = catalog()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.d = Final(self.roster, self.folder)

    def test_catalog(self):
        self.assertEqual(len(COACHES), 7)
        for seed in range(3301, 3317):
            for unit in (64, 128):
                for coach in COACHES:
                    card = Card(seed, unit, twin=coach)
                    self.assertEqual(card.names[0], card.names[1])
                    self.assertEqual(self.roster[card.names[0]].mode, "academy")
        for kw in (
            {"seed": 3317},
            {"key": 333102},
            {"field": ("Academy",) * 3},
            {"unit": 60},
            {"twin": "Fake"},
        ):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                Card(**kw)

    def test_controls(self):
        d = self.d
        d.key("left")
        d.key("u")
        d.key("q")
        self.assertEqual(d.card.field, COACHES[2:5])
        self.assertEqual((d.card.seed, d.card.unit), (3316, 64))
        for i in range(15):
            d.key(str(1 + i % 3))
            self.assertEqual(len(set(d.card.names)), 3)
        d.key("c")
        seen = set()
        for _ in COACHES:
            d.key("1")
            seen.add(d.card.twin)
        self.assertEqual(seen, set(COACHES))
        d.key("r")
        self.assertIn(d.card.key, FRESH)
        d.key("space")
        for lane in d.heat.lanes:
            self.assertEqual(lane.body.key, d.card.key)
            self.assertEqual(lane.body.t, 0)
        d.key("escape")
        d.key("d")
        self.assertEqual(d.card.key, DEFAULT)
        self.assertFalse(list(self.folder.iterdir()))

    def test_real_time_and_review(self):
        d = self.d
        ui = Field(self.roster)
        ui.draw(d)
        d.act(*ui.target(1550, 324))
        self.assertEqual(d.card.twin, "Academy")
        ui.draw(d)
        d.act(*ui.target(1345, 841))
        d.tick(1.0)
        d.blur()
        d.tick(10.0)
        self.assertEqual((d.screen, d.timer), ("paused", 2.0))
        d.key("space")
        d.tick(2.0)
        d.tick(0.019)
        self.assertEqual([l.body.t for l in d.heat.lanes], [0, 0])
        d.tick(0.001)
        self.assertEqual(d.ms, 20)
        self.assertEqual([l.body.t for l in d.heat.lanes], [3, 3])
        d.tick(1.98)
        live = ui.draw(d).copy()
        d.key("left")
        self.assertEqual(d.ms, 2000)
        d.key("s")
        d.tick(0.8)
        self.assertEqual(d.ms, 2200)
        d.tick(48.0)
        self.assertEqual(d.screen, "score")
        d.score()
        self.assertEqual(d.screen, "results")
        calls = [l.body.t for l in d.heat.lanes]
        d.key("space")
        d.tick(2.0)
        replay = ui.draw(d)
        # All pixels in the field of play match the live stadium at that instant.
        np.testing.assert_array_equal(live[396:940], replay[396:940])
        d.key("left")
        d.tick(55.0)
        self.assertEqual((d.screen, d.ms), ("paused", 1998))
        d.key("right")
        self.assertEqual(d.ms, 2000)
        d.key("space")
        d.tick(12.0)
        self.assertEqual(d.screen, "results")
        self.assertEqual([l.body.t for l in d.heat.lanes], calls)
        self.assertEqual(list(self.folder.iterdir()), [d.saved])
        verify(d.saved, self.roster)
        fake = json.loads(d.saved.read_text())
        fake["lanes"][1]["trace"] = fake["lanes"][0]["trace"]
        bad = self.folder / "fake.json"
        bad.write_text(json.dumps(fake))
        with self.assertRaises(ValueError):
            verify(bad, self.roster)

    def test_three_lanes_with_original_judge(self):
        for seed, unit in ((3301, 128), (3316, 64)):
            with self.subTest(seed=seed), Students(seed=seed) as students:
                d = Final(self.roster, self.folder, Card(seed, unit))
                d.start()
                d.tick(3.0)
                d.tick(14.0)
                d.score()
                for lane, arm in zip(d.heat.lanes, ("direct", "ramp", "academy"), strict=True):
                    path, _ = students.source(arm, unit)
                    result, bars, e = trial(path, "race", DEFAULT)
                    self.assertEqual(result, lane.result)
                    self.assertEqual(bars, lane.bars)
                    np.testing.assert_array_equal(e.trace[: lane.stop + 1], lane.poses)
                d.key("r")
                self.assertEqual((d.screen, d.ms), ("count", 0))
        self.assertEqual(len(list(self.folder.iterdir())), 2)

    def test_unwritable_folder_keeps_result(self):
        path = self.folder / "blocked"
        path.write_text("preserved")
        d = Final(self.roster, path, Card(twin="Academy"))
        d.start()
        d.tick(3.0)
        d.tick(12.0)
        d.score()
        self.assertEqual(d.screen, "results")
        self.assertIsNone(d.saved)
        self.assertIn("receipt", d.error)
        self.assertEqual(path.read_text(), "preserved")
