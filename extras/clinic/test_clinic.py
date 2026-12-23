from unittest import TestCase

import numpy as np
from academy.train import Practice
from academy.projection import Students
from actors import actor
from clinic.train import Clinic, PILOT, settle_units


class Study(TestCase):
    def test_reward_window(self):
        def credit(x, y):
            return settle_units(x, y, 6., 3., 0., 0.)
        self.assertEqual(credit(5, 12), 855.)
        self.assertEqual(credit(6, 5), 0.)
        self.assertEqual(credit(6, 8)+credit(8, 11), 855.)
        self.assertLess(settle_units(6., 7., 6., 4., .6, .15), 285.)

    def test_rewards_are_additive_and_trajectories_match(self):
        with Students(seed=3301) as s:
            act = actor(s.source("academy", 128)[0])
            original = Practice(["race"], 731002, 0, 2)
            lanes = [Clinic(1, 731002, 0, PILOT[a]) for a in ("practice","clear","settle","both")]
            o = original.begin("race", 330000)
            for e in lanes:
                np.testing.assert_array_equal(e.begin("race", 330000), o)
            differences = np.zeros(4)
            while not original.stop:
                a = act(o)
                o, reward, end, cut, _ = original.step(a)
                outputs = [e.step(a) for e in lanes]
                for b, v in zip(lanes, outputs):
                    np.testing.assert_array_equal(o, v[0])
                    np.testing.assert_array_equal(original.data.qpos, b.data.qpos)
                    self.assertEqual((end, cut), v[2:4])
                delta = np.array([v[1] for v in outputs]) - reward
                self.assertEqual(delta[0], 0.)
                self.assertAlmostEqual(delta[3], delta[1] + delta[2])
                differences += abs(delta)
            self.assertTrue((differences[1:] > 0).all())

    def test_summary_carries_failures(self):
        from clinic.score import summary
        xs = [dict(source="academy", parent=3301, arm="test", slot=16, key=k,
                   success=1-k, stop=4700-k*4000, prefix=3-k*2, fall=700 if k else -1,
                   hit=500 if k else -1, to24=1-k, to15=1-k, metres=24-k*16, sweep="")
              for k in (0, 1)]
        (row,) = summary(xs)
        self.assertEqual((row["n"], row["passes"], row["falls"], row["contacts"]), (2, 1, 1, 1))
        self.assertEqual((row["one"], row["two"], row["three"]), (2, 1, 1))
        self.assertAlmostEqual(row["seconds"], 9.4)
