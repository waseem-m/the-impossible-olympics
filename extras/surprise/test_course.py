import unittest
import numpy as np
from surprise import course as c


class PhysicalChecks(unittest.TestCase):
    def test_dynamic_and_inputs(self):
        e = c.environment()
        o = c.reset(e, 9500000, ((0, 0), (4, 1), (12, 2), (20, 3), (28, 0)))
        a = np.full(6, .12, dtype=np.float32)
        for t in range(34):
            self.assertEqual(e.w, 0 if t < 4 or t >= 28 else 1 + (t-4)//8)
            self.assertAlmostEqual(e.model.opt.gravity[2], -9.81*(.25 if e.w == 1 else 1))
            np.testing.assert_array_equal(e.model.geom_friction[:, 0], e.coeff*(.05 if e.w == 2 else 1))
            seen = c.body(o)
            alternatives = c.possibilities(seen)
            np.testing.assert_array_equal(alternatives[e.w], o)
            for false in alternatives:
                np.testing.assert_array_equal(c.body(false), seen)
            motor = e.motor
            o, _, done, _, _ = e.step(a)
            self.assertFalse(done)
            np.testing.assert_allclose(e.data.ctrl, np.r_[a[:3], a[3:]*motor], atol=1e-7)
        self.assertEqual(e.model.opt.timestep, .002)
        self.assertEqual(e.skip, 4)
        e.close()

    def test_schedules_and_restoration(self):
        x = np.linspace(0, 20, 2501) ** 2
        m = c.measure(1, "mix", c.rn.worlds("mix", 2500), x, False)
        self.assertAlmostEqual(m["recovery"], 17**2 - 15**2)
        k = c.measure(1, "mix", c.rn.worlds("mix", 2500), x[:2001], True)
        self.assertAlmostEqual(k["recovery"], 16**2 - 15**2)
        self.assertFalse(k["steady"])
        self.assertTrue(k["restored"])
        self.assertEqual(c.plan("leg", 9500001)[1][0], c.plan("moon", 9500001)[1][0])

    def test_no_spill_between_resets(self):
        e = c.environment()
        c.reset(e, 9500002, c.plan("mix", 9500002))
        h = c.state_digest(e)
        for w in (2, 1, 3):
            e.world(w)
            e.step(np.zeros(6))
            c.reset(e, 9500002, c.plan("leg", 9500002))
            self.assertEqual(h, c.state_digest(e))
        e.close()
