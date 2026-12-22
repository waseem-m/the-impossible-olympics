"""Scoring, clock isolation and incremental simulation on development starts."""

import unittest

import numpy as np

from actors import actor
from academy.bell import Heat, Lane, leaders
from academy.clock_check import experiment
from academy.exam import trial
from academy.projection import Students


class Finals(unittest.TestCase):
    def test_judge(self):
        missed = dict(success=0, finish=None)
        early = dict(success=1, finish=1200)
        late = dict(success=1, finish=3200)
        self.assertEqual(leaders([missed, missed]), [])
        self.assertEqual(leaders([late, missed, early]), [3])
        self.assertEqual(leaders([early, early, late]), [1, 2])

    def test_live_steps_and_clock(self):
        with Students() as school:
            path, _ = school.source("academy", 128)
            standard = Lane(actor(path), 333001)
            other = Lane(actor(path), 333001, 20)
            h = Heat((standard, other))
            self.assertEqual(h.tick, 0)
            with self.assertRaises(ValueError):
                h.record()
            self.assertEqual(standard.body.t, 0)
            h.next_frame()
            self.assertEqual((h.ms, standard.body.t), (20, 3))
            np.testing.assert_array_equal(standard.opening[0], other.opening[0])
            np.testing.assert_array_equal(standard.poses[:5], other.poses[:5])
            self.assertEqual(np.flatnonzero(standard.opening[1] != other.opening[1]).tolist(), [17])
            h.finish()
            before = h.record()
            h.next_frame()
            self.assertEqual(h.record(), before)
            self.assertEqual(before["end"], max(l["stop"] for l in before["lanes"]))
            row, bars, e = trial(path, "race", 333001)
            self.assertEqual(standard.result, row)
            self.assertEqual(standard.bars, bars)
            np.testing.assert_array_equal(standard.poses, e.trace[: row["stop"] + 1])

    def test_same_reset_and_bad_input(self):
        def idle(_):
            return np.zeros(6, dtype=np.float32)

        with self.assertRaises(ValueError):
            Heat([Lane(idle, 333001), Lane(idle, 333002)])
        with self.assertRaises(ValueError):
            Lane(idle, 333001, 99)
        with self.assertRaises(ValueError):
            Lane(lambda _: np.ones(6) * 2, 333001).act()
        h = Heat([Lane(idle, 333001), Lane(idle, 333001)])
        h.finish()
        a, b = h.record()["lanes"]
        self.assertEqual(a, b)

    def test_normal_branch_matches_reference(self):
        with Students() as school:
            for name in ("academy", "direct", "mix"):
                path, _ = school.source(name, 128)
                case = experiment(path, 333001)
                self.assertEqual(case["first_change"], 1)
                self.assertGreater(float(case["second_delta"]), 0)
