"""Asymmetric publication checks. Constructed measurements never enter a report."""

import unittest

import numpy as np

from academy.analysis import estimate, sign_p
from academy.examine import PASSKEYS, SEEDS
from academy.validate import agreement, match_record, randomization, inference, effects, FAMILY


class Verification(unittest.TestCase):
    def test_race_rulings_use_only_mutual_finish_times(self):
        def rows(stops):
            return [dict(key=i, success=stop > 0, stop=abs(stop)) for i, stop in enumerate(stops)]

        left = rows([50, 1000, -2, 200, 2400, 3000, -2])
        right = rows([100, 900, -3, 200, -1, -3, 1])
        result = match_record(left, right)
        self.assertEqual((result["win"], result["loss"], result["tie"]), (3, 2, 1))
        self.assertEqual((result["both_out"], result["both_valid"]), (1, 3))
        self.assertAlmostEqual(result["net"], 1 / 7)
        self.assertAlmostEqual(result["time_delta_s"], 1 / 30)
        self.assertAlmostEqual(match_record(right, left)["time_delta_s"], -1 / 30)
        self.assertEqual(match_record(left[4:], right[4:])["time_delta_s"], "")
        with self.assertRaises(AssertionError):
            match_record(left, right[::-1])

    def test_native_totals_can_hide_opposite_disagreements(self):
        baseline = dict(
            jumps=38,
            passes=11,
            native_jumps=38,
            native_passes=11,
            trace="a1" * 32,
            terminal_differences=0,
            pass_differences=0,
            jump_differences=0,
            timing_differences=0,
            hit_differences=0,
        )
        agreement(baseline)
        for field in (
            "native_passes",
            "native_jumps",
            "pass_differences",
            "hit_differences",
            "jump_differences",
            "terminal_differences",
            "timing_differences",
        ):
            with self.subTest(field=field), self.assertRaises(AssertionError):
                agreement({**baseline, field: 2})

    def test_counting_signs_with_ties(self):
        for d in (
            [33, 0, -2, 7, -22],
            [0] * 16,
            [4] * 15 + [-6],
            [96, 2, 2, -3, -3, 0, 4, 1, -1, 17],
        ):
            self.assertAlmostEqual(randomization(d), sign_p(np.array(d) / 96.0))
        self.assertEqual(randomization([-5, 0, -5, 0, 8]), 1.0)
        self.assertEqual(randomization([10, 0, 10, 0, 1]), 0.25)

    def test_counts_and_intervals(self):
        raw = [0, -5, 1, 87, 20, 14, -1, -2, 20, -1, 0, 0, 6, 4, -3, 2]
        found = inference(raw, 96)
        ref = estimate(np.array(raw) / 96.0, 0.9875)
        for k, v in ref.items():
            self.assertAlmostEqual(found[k], v)

    def test_unequal_arms_detect_swaps(self):
        finals = {("direct", s): 0 for s in SEEDS}
        rows = []
        for j, a in enumerate(FAMILY):
            counts = [j + 1 if i <= j else 0 for i in range(16)]
            finals.update({(a, s): c for s, c in zip(SEEDS, counts, strict=True)})
            row = inference(counts, len(PASSKEYS))
            rows.append(dict(arm=a, holm=1.0, **row))
        from academy.analysis import holm

        for r, p in zip(rows, holm([v["sign_p"] for v in rows]), strict=True):
            r["holm"] = p
        effects(finals, rows)
        rows[0]["estimate"] = rows[1]["estimate"]
        with self.assertRaises(AssertionError):
            effects(finals, rows)
