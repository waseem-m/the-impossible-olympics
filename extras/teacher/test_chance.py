import unittest
import numpy as np
from unittest.mock import patch
from teacher import chance as d


def seen(k):
    x = np.zeros(413, np.float32)
    if k is not None:
        x[18+k] = 1.5
    return x


class TestBranches(unittest.TestCase):
    def test_measurement(self):
        self.assertIsNone(d.range_m(seen(None)))
        for k in range(14):
            self.assertAlmostEqual(d.range_m(seen(k)), k*.4-1.6)
        self.assertAlmostEqual(d.range_m((seen(4)+seen(5))*.5), .2)

    def test_single_call(self):
        asked = []
        actor = d.Athlete(lambda x: asked.append(x) or 2)
        with patch.object(d.b, "old_action", lambda n,x: np.zeros(6,np.float32)):
            for i in (13,8,0,None,13,8,0,None,13,9):
                np.testing.assert_array_equal(actor(seen(i)), 0)
            for _ in range(15):
                self.assertAlmostEqual(actor(seen(8))[0], .45)
            np.testing.assert_array_equal(actor(seen(4)), 0)
        self.assertEqual(actor.tick, 10)
        self.assertEqual(len(asked), 1)
        np.testing.assert_array_equal(asked[0], seen(8))

    def test_matching_controls_and_clip(self):
        for j, (gap, joint, delta) in enumerate(d.OPTIONS[1:], 1):
            policy = d.Offset(j)
            u = np.full(6, .75*np.sign(delta), np.float32)
            with patch.object(d.b, "old_action", lambda n,x: u.copy()):
                choice = policy(seen(8))
                if gap == 1.1:
                    np.testing.assert_array_equal(choice, u)
                    choice = policy(seen(6))
                expected = u.copy()
                expected[joint] = np.sign(delta)
                np.testing.assert_array_equal(choice, expected)
                for _ in range(14):
                    np.testing.assert_array_equal(policy(seen(None)), expected)
                np.testing.assert_array_equal(policy(seen(5)), u)

    def test_restoration(self):
        task = "race"
        key = d.b.TRAIN.start
        old = d.practice()[task, key]
        state = d.before(key, task)
        row, q, _ = d.suffix(state, 0)
        self.assertEqual(old["trace"], row["trace"])
        self.assertEqual(old["actions"], row["actions"])
        for j in (11, 16):
            row, q, _ = d.suffix(state, j)
            self.assertEqual(d.check(row, q, j, state[0].t), row["steps"])
        again, _, _ = d.suffix(state, 0)
        self.assertEqual(old["trace"], again["trace"])
