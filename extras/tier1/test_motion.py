"""No historical exams. Pure schedule checks and short comparisons with native simulators."""
import unittest

import numpy as np
from tier1.common import EVENTS, HZ, LEVELS, SEEDS, GRID
from tier1.lane import Lane, schedule, school
from race20 import Race20
from walk import Walk
from pilots import reset_key


class Motion(unittest.TestCase):
    def test_exposure(self):
        for body in HZ:
            for seed in SEEDS[body]:
                for w in (0, 1, 50, 257):
                    fixed, dynamic = (school(body, a, seed, w) for a in ("T5", "T6"))
                    np.testing.assert_array_equal(fixed[0], dynamic[0])
                    for law, n in enumerate((3, 1, 1, 1)):
                        self.assertTrue(((fixed == law).sum(1) == n).all())
                        self.assertTrue(((dynamic == law).sum(1) == n).all())
                    self.assertTrue(((dynamic != fixed).sum(0) == 7*HZ[body]).all())
                    self.assertTrue(((np.diff(dynamic, axis=0) != 0).sum(0) == 2).all())

    def test_medleys(self):
        for body, hz in HZ.items():
            for k in (6150000, 6150001):
                for t in GRID:
                    forward, a, b = schedule(body, k, "moon_ice", t)
                    reverse, _, _ = schedule(body, k, "ice_moon", t)
                    self.assertTrue((forward[a:b]+reverse[a:b] == 3).all())
                    self.assertEqual(a, t*hz)
                    self.assertEqual(b, a+7*hz)
                    self.assertEqual(np.count_nonzero(forward), b-a)
                    self.assertLessEqual(abs(int((forward == 1).sum()-(forward == 2).sum())), 1)

    def test_continuity_and_motors(self):
        for b in HZ:
            e = Lane(b)
            e.reset()
            before = e.initial.copy()
            for w in (1, 2, 3, 0):
                e.world(w)
                np.testing.assert_array_equal(np.r_[e.data.qpos, e.data.qvel], before)
                self.assertEqual(e.model.opt.gravity[2], e.gravity*(.25 if w == 1 else 1.))
                np.testing.assert_array_equal(e.model.geom_friction[:, 0], e.friction*(.05 if w == 2 else 1.))
                gauges = e.obs()[17:20] if e.cat else e.obs()[18:]
                np.testing.assert_allclose(gauges, [-.75*(w == 1), -.95*(w == 2), -.65*(w == 3)])
            e.world(3)
            e.step(np.ones(6))
            np.testing.assert_array_equal(e.data.ctrl, [.35]*3+[1.]*3 if e.cat else [1.]*3+[.35]*3)

    def test_old_cat(self):
        old = Race20("Blitz", 101, 0)
        new = Lane("cat", seed_id=101)
        a, _ = old.reset()
        b, _ = new.reset()
        random = np.random.default_rng(6150010)
        for _ in range(400):
            np.testing.assert_array_equal(a, b)
            u = random.uniform(-1, 1, 6).astype("f")
            a, *r = old.step(u)
            b, *s = new.step(u)
            self.assertEqual(r, s)
            np.testing.assert_array_equal(old.data.qpos, new.data.qpos)
        self.assertEqual(new.t, 400)

    def test_old_walk(self):
        old, new = Walk(scaled=True), Lane("biped")
        k = 6150012
        a, _ = old.reset(seed=reset_key("walker2d", k))
        b, _ = new.reset(options=dict(key=k, tape=schedule("biped", k, "earth")[0]))
        random = np.random.default_rng(6150013)
        while True:
            np.testing.assert_array_equal(a, b[:18])
            u = random.uniform(-1, 1, 6).astype("f")
            a, *r = old.step(u)
            b, *s = new.step(u)
            self.assertEqual(r, s)
            if r[1]:
                break

    def test_deadline_after_falls(self):
        for arm in ("T8", "random"):
            e = Lane("biped", arm, 0, 0, lambda *_: True)
            e.reset()
            for _ in range(2500):
                _, _, end, _, _ = e.step(np.zeros(6))
                if end:
                    e.reset()
            _, _, counts, falls, first = e.last
            self.assertGreater(falls, 0)
            self.assertLess(first, 2500)
            self.assertEqual(list(sorted(counts)), [0, 0, 875, 1625])
            self.assertEqual(e.t, 0)
            self.assertEqual(e.window, 1)


if __name__ == "__main__":
    unittest.main()
