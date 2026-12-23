"""Brute-force tests with unequal rows, duplicate bootstrap keys and differing laws."""
import unittest
from itertools import permutations
import numpy as np
from tier1.uncertainty import reassign, adaptation, sign_test, estimate, holm, samples


class Inference(unittest.TestCase):
    def test_exact_shuffle(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(3, 4, 3, 6))
        c = rng.integers(0, 6, size=x.shape[:-1])
        for slots in ([0, 1, 2, 3], [0, 2, 0, 3], [2, 2, 2, 2]):
            w = np.bincount(slots, minlength=4)[None]/4.
            exact = np.mean([np.mean([x[r, i, j, c[r, src, j]]
                for i, src in zip(slots, perm) for j in range(3)])
                for r in range(3) for perm in permutations(slots)])
            self.assertAlmostEqual(reassign(x, c, w).mean(), exact)

    def test_nuisance_clock(self):
        x = np.arange(3*6*3*9).reshape(3, 6, 3, 9)
        fixed = np.tile([4, 5, 2], (3, 1))
        result = adaptation(x, np.broadcast_to(fixed[:, None], x.shape[:-1]), fixed)
        self.assertFalse(result["passes"])
        for term in ("benefit_reassigned", "benefit_fixed"):
            np.testing.assert_allclose(result[term]["family"], 0., atol=1e-10)

    def test_block_effect(self):
        a = np.tile([1., 2., 3.], (96, 1)).T
        r = estimate(a)
        self.assertEqual(r["sign"], .25)
        self.assertAlmostEqual(r["effect"], 2.)
        self.assertAlmostEqual(sign_test(np.array([0., 0., 0.])), 1.)
        self.assertAlmostEqual(holm(dict(enumerate([1., .01]+[.3]*6)))[1], .08)


if __name__ == "__main__":
    unittest.main()
