"""Independent sign, missingness and pose-time checks for the jump photographs."""
import unittest
import csv
import numpy as np
from tools.posture import component,peak_pose,anatomy
from tests.evidence import DATA as OUT


def pose(z,g):
    return dict(where=1,com_z=z,signed_gap=g,peak_gap=max(0.,g),
                correction=max(0.,-g),down=z-g,maximum_z=z+.09)


class PostureTests(unittest.TestCase):
    def test_higher_body_with_longer_reach(self):
        r=component(pose(.8,.2),pose(1.05,.31))
        self.assertAlmostEqual(r["gap"],11.)
        self.assertAlmostEqual(r["centre"],25.)
        self.assertAlmostEqual(r["apex"],25.)
        self.assertAlmostEqual(r["reach"],-14.)
        self.assertEqual(r["floor"],0.)

    def test_positive_correction_when_higher_reading_leaves_overlap(self):
        r=component(pose(.92,.21),pose(.87,-.025))
        self.assertAlmostEqual(r["gap"],-21.)
        self.assertAlmostEqual(r["centre"],-5.)
        self.assertAlmostEqual(r["reach"],-18.5)
        self.assertAlmostEqual(r["floor"],2.5)
        w=pose(.93,.26)
        w.update(where=0)
        with self.assertRaises(AssertionError):
            component(pose(.92,.21),w)

    def test_peak_matches_exact_tick_and_is_offset_invariant(self):
        for task,folder in (("cat","gauge-check"),("walk","slope1")):
            f=OUT/"examples"/folder
            if not (f/"branches.csv").is_file():
                self.skipTest("requires two filmed development starts")
            with (f/"branches.csv").open() as tape:
                rows=[r for r in csv.DictReader(tape) if r["key"]=="81001"]
            m,ids,_,names=anatomy(task)
            for row in rows:
                branch=row["branch"]
                with np.load(f/f"{task}-81001-{branch}.npz") as z:
                    q=z["q"].copy()
                    gap=z["gap"]
                    k=int(row["peak_at"])
                photo,s=peak_pose(task,row,q)
                self.assertEqual(s["where"],1)
                self.assertAlmostEqual(s["signed_gap"],gap[k],11)
                self.assertAlmostEqual(k*m.opt.timestep,s["peak_time"])
                self.assertIn(s["lowest"],names)
                self.assertEqual(len(photo["points"]),4*len(ids))
                q[:,0]-=341.781
                copy,after=peak_pose(task,row,q)
                self.assertAlmostEqual(after["com_z"],s["com_z"])
                self.assertEqual(copy,photo)

    def test_unreached_is_missing(self):
        for task in ("cat","walk"):
            photo,s=peak_pose(task,dict(peak_at=-1,peak_gap=0,bar=9),np.zeros((3,9)))
            self.assertIsNone(photo)
            self.assertIsNone(s["com_z"])
            self.assertEqual(s["where"],0)

