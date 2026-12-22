"""Separate sampled actions and optimization checks, including the initial state."""

import csv
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory

from academy.exploration import (
    ARMS,
    CURVE,
    MOTORS,
    MOTOR_DRAWS,
    RATIO_CHECKS,
    count,
    read,
)


class Measures(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(MOTOR_DRAWS, 4_718_592)
        self.assertEqual(RATIO_CHECKS, 5_505_024)
        self.assertEqual(count(0.25, 4), 1)
        self.assertEqual(count(1413 / 14336, 14336), 1413)
        for value in [0.3, 1.5, -0.5, float("nan")]:
            with self.assertRaises(ValueError):
                count(value, 4)

    def test_distinct_measures(self):
        # Choose different constant counts for each of the two denominators.
        ledger = {(a, 5): dict(last_std=0.35, saturation=0.125, clip=0.25) for a in ARMS}
        rows = [
            dict(
                arm=a,
                seed=5,
                unit=u,
                motor_over=MOTOR_DRAWS // 8,
                ratio_outside=RATIO_CHECKS // 4,
                **{k: (i + 1) / 10 for i, k in enumerate(MOTORS)},
            )
            for a in ARMS
            for u in CURVE[1:]
        ]
        with TemporaryDirectory() as td:
            path = Path(td) / "windows.csv"

            def dump():
                with path.open("w") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)

            dump()
            series = read(path, ledger, [5])["direct"][0]
            self.assertEqual(series["motor"], [None] + 16 * [0.125])
            self.assertEqual(series["ratio"], [None] + 16 * [0.25])
            self.assertEqual(series["spread"][0], 0.5)
            self.assertAlmostEqual(series["spread"][-1], 0.35)
            rows[-1]["motor_over"] = RATIO_CHECKS // 4
            dump()
            with self.assertRaises(AssertionError):
                read(path, ledger, [5])
            rows[-1]["motor_over"] = MOTOR_DRAWS // 8
            rows[-1]["unit"] = 120
            dump()
            with self.assertRaises(AssertionError):
                read(path, ledger, [5])
