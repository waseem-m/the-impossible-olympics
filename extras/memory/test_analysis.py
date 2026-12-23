import csv
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from academy.tables import TYPE
from memory.analysis import joint, main_keys, restart_keys, primary, transfer_curve, parse
from memory.records import combine
from memory.study import ARMS, SEEDS, PROBE


class Analysis(unittest.TestCase):
    def test_holm_and_signed_effects(self):
        zero = np.zeros((len(SEEDS), len(PROBE)), "u1")
        data = {a: zero.copy() for a in ARMS}
        data["coach"][:, :18] = 1
        data["recent"][:] = 1
        data["late"] = data["coach"].copy()
        table = {r["reference"]: r for r in primary(data)}
        self.assertEqual(table["plain"]["direction"], "higher")
        self.assertEqual(table["plain"]["estimate"], .75)
        self.assertTrue(0 < table["plain"]["cross_lower"] < .75)
        self.assertEqual(table["recent"]["direction"], "lower")
        self.assertEqual(table["recent"]["upper"], -.25)
        self.assertEqual(table["late"]["direction"], "inconclusive")
        self.assertEqual(table["late"]["holm"], 1.)

    def test_pairing(self):
        stand = np.zeros(4, dtype=TYPE)
        stand["key"] = np.arange(4)
        run = stand.copy()
        stand["success"] = [0, 1, 0, 1]
        run["success"] = [0, 0, 1, 1]
        run["leads"] = 6
        run["late"][-1] = 1
        self.assertEqual(set(joint(stand, run).values()), {1})
        with self.assertRaises(AssertionError):
            joint(stand, run[::-1])

    def test_known_area(self):
        self.assertAlmostEqual(transfer_curve(np.array([0., 1., 1., 0.])), 2/3)
        self.assertEqual(transfer_curve(np.ones(4)), 1.)
        self.assertEqual(transfer_curve(np.zeros(4)), 0.)

    def test_exact_exam_schedule(self):
        for group in (main_keys(), restart_keys()):
            keys = [(*tag, k) for tag, block in group for k in block]
            self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(len(keys), 16*6*4*48)

    def test_original_academy_rows(self):
        from academy.examine import examine
        from academy.exam import trial
        from academy.projection import Students
        from academy.analysis import save
        with TemporaryDirectory() as d, Students(seed=3301) as s:
            path, _ = s.source("academy", 128)
            root = Path(d)
            tasks = ("stand", "recover", "run", "up", "race", "stride", "low", "tour")
            for i, t in enumerate(tasks):
                row = examine((path, "plain", 128, t, 423000+i))
                save(root / f"{i}.csv", [dict(seed=4101, **row)])
            combine([root / f"{i}.csv" for i in range(len(tasks))], root / "file.gz")
            with gzip.open(root / "file.gz", "rt") as f:
                records = list(csv.DictReader(f))
            self.assertEqual(len(records), len(tasks))
            for i, (row, t) in enumerate(zip(records, tasks)):
                tag = 4101, "plain", 128, t, 423000+i
                decoded = np.array([parse(row, tag, False)], dtype=TYPE)
                self.assertEqual(decoded["success"][0], int(row["success"]))
                row["key"] = 11
                with self.assertRaises(AssertionError):
                    parse(row, tag, False)
            sample = trial(path, "race", 423100)[0]
            save(root / "restart.csv", [dict(seed=4101, slot=16, arm="fresh", **sample)])
            with (root / "restart.csv").open() as f:
                test = next(csv.DictReader(f))
            parse(test, (4101, "fresh", 16, "race", 423100), True)
