"""Asymmetric examples compare exact analytical credit with separate hybrids."""
from itertools import product
import unittest

import numpy as np

from rival import window as w


def outcomes(x,alive,act):
    """Sum the probabilities of all binary action sequences, including redundant tails."""
    n,m = act.shape
    totals = np.zeros(n)
    for k in range(n):
        for actions in product((0,1),repeat=m):
            index = next((j for j,b in enumerate(actions) if b and alive[k,j]),m)
            q = np.where(actions,act[k],1.-act[k])
            totals[k] += q.prod()*x[k,index]
    return totals.mean()


class Matching(unittest.TestCase):
    def test_wait_after_fall_can_change_shuffle(self):
        # The clock announces at the second time when possible.
        x = np.array([[10.,2.,2.],[10.,1.,8.]])
        a = np.array([[True,False],[True,True]])
        p = np.array([[0.,1.],[0.,1.]])
        pmf,steps,clock = w.replace(x,a,p)
        self.assertEqual(clock,1.5)
        self.assertEqual(x.mean(0)@pmf.mean(0)-clock,1.75)
        np.testing.assert_equal([v["gain"] for v in steps],[0.,0.])

    def test_exact_pair(self):
        x = np.array([[5.,2.],[1.,8.]])
        a = np.array([[True],[True]])
        p = np.array([[0.],[1.]])
        pmf,parts,m = w.replace(x,a,p)
        self.assertEqual(m,4.)
        self.assertEqual(parts[0]["gain"],2.5)
        self.assertEqual(w.cost(x,pmf),1.5)
        self.assertEqual(w.replace(x,a,1.-p)[1][0]["gain"],-2.5)

    def test_stochastic_hybrids(self):
        x = np.array([[1.,2.,3.,4.],[4.,9.,9.,9.],[3.,9.,2.,2.],[2.,4.,8.,1.]])
        a = np.array([[1,1,1],[1,0,0],[1,1,0],[1,1,1]],bool)
        p = np.array([[.2,.3,.4],[.7,.5,.9],[.4,.7,.1],[.5,.2,.9]])
        pmf,parts,clock = w.replace(x,a,p)
        q = np.tile([r["clock"] for r in parts],(len(p),1))
        v = outcomes(x,a,q)
        self.assertAlmostEqual(v,clock)
        for row in parts:
            j = row["index"]
            q[:,j] = p[:,j]
            next_value = outcomes(x,a,q)
            self.assertAlmostEqual(row["gain"],v-next_value)
            v = next_value
        self.assertAlmostEqual(v,w.cost(x,pmf))

    def test_uncovered_state_cannot_change_any_cost_for_a_blind_policy(self):
        a = np.ones((3,2),bool)
        x = np.arange(9,dtype=float).reshape(3,3)
        p = np.ones((3,2))
        for choice in (0.,1.):
            pmf,parts,clock = w.replace(x,a,p,choice)
            self.assertEqual(parts[1]["eligible"],0.)
            self.assertEqual(parts[1]["clock"],choice)
            self.assertEqual(clock,w.cost(x,pmf))

    def test_reject_regained_risk_after_fall(self):
        with self.assertRaises(AssertionError):
            w.replace(np.ones((1,3)),np.array([[False,True]]),np.zeros((1,2)))


if __name__=="__main__":
    unittest.main()
