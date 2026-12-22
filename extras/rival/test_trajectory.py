"""The chance that an actor reaches a decision belongs in the policy's exact expectation."""
import unittest

import numpy as np
import torch

from rival import trajectory as r


class Exploration(unittest.TestCase):
    def test_hazard(self):
        alive = np.array([[1,1,1],[1,1,0],[0,0,0]],bool)
        h = np.array([[.5,.4,.7],[.5,.4,.75],[.4,.2,.3]])
        np.testing.assert_allclose(r.law(h,alive),
                                  [[.5,.2,.21,.09],[.5,.2,.0,.3],[0,0,0,1]])
        alive[2,1] = True
        self.assertRaises(AssertionError,r.law,h,alive)

    def test_reproduction(self):
        states,_,_,_,practice = r.documents()
        rules = r.g.StopRule(states["start-7101"])
        before = torch.random.get_rng_state()
        for mode in r.g.MODES:
            summary = r.measure(practice,mode,states["start-7101"])
            choices = r.g.assign(practice,mode,rules)
            self.assertEqual(summary["deterministic"],r.g.point(practice,choices)[:,0].mean())
            self.assertGreater(summary["entropy"],0.)
        self.assertTrue(torch.equal(before,torch.random.get_rng_state()))


if __name__=="__main__":
    unittest.main()
