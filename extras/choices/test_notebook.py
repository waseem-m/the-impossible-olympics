"""Incomplete returns must be enough to reproduce the update."""
import unittest

import numpy as np
import torch

from choices import notebook as n, core as c, second as s


def example():
    rng = np.random.default_rng(41)
    return c.Races(np.arange(4), rng.uniform(2,10,(4,21)), np.ones((4,20), bool),
                   rng.normal(size=(4,20,7)))


class Notebook(unittest.TestCase):
    def test_partial(self):
        table = example()
        known = np.zeros((1,4,21),bool)
        known[0,0,[1,7,9]] = True
        known[0,1,10] = True
        known[0,3,[3,20]] = True
        table.active[3,2:] = False
        table.costs[0,[1,7,9]] = [2.,6.,10.]
        x,a,d = n.restrict(table,known,"cpu")
        self.assertEqual(a.nonzero().tolist(), [[0,0,1],[0,0,7]])
        self.assertEqual(int(x.any(2).sum()),2)
        l = torch.zeros_like(a, dtype=torch.float32, requires_grad=True)
        y,w = n.advice(l,a,d)
        self.assertFalse(y.requires_grad or w.requires_grad)
        self.assertAlmostEqual(float(y[0,0,1]), float(torch.sigmoid(torch.tensor(6./8))))
        self.assertAlmostEqual(float(y[0,0,7]), float(torch.sigmoid(torch.tensor(4./8))))
        self.assertAlmostEqual(float(w[0,0,1]), 2/3)
        self.assertAlmostEqual(float(w[0,0,7]), 1/3)
        z = (c.law(l,a)*d).sum(-1)
        self.assertEqual(z[0,0].item(), 5.)
        self.assertEqual(z[0,2].item(), 0.)
        z.sum().backward()
        self.assertTrue(torch.equal(l.grad.ne(0),a))

    def test_hidden_outcomes(self):
        table = example()
        mask = np.random.default_rng(31).uniform(size=table.costs.shape)<.25
        known = np.stack([mask,mask])
        known[:,2] = False
        before = n.restrict(table, known, "cpu")
        init = c.bundle([44,44],"cpu")
        a,trace,_ = n.fit(init,table,known,[True,False],"cpu",steps=12)
        table.features[~before[1][0].numpy()] = np.nan
        table.costs[~known[0]] = np.nan
        table.active[~known[0,:,:20]] = False
        after = n.restrict(table, known, "cpu")
        for lhs,rhs in zip(before,after):
            self.assertTrue(torch.equal(lhs,rhs))
        b,again,_ = n.fit(init,table,known,[True,False],"cpu",steps=12)
        np.testing.assert_array_equal(trace,again)
        for lhs,rhs in zip(a,b):
            self.assertTrue(torch.equal(lhs,rhs))

    def test_full_grid_recovery(self):
        table = example()
        table.active[2,15:] = False
        init = c.bundle([11,12],"cpu")
        known = np.ones((2,4,21),bool)
        x,a,d = n.restrict(table,known,"cpu")
        l = c.logits(init,x)
        _,u,v = table.tensors(["state"]*2,"cpu")
        p,t = s.feedback(l,u,v)
        q,w = n.advice(l,a,d)
        self.assertTrue(torch.equal(w,t))
        self.assertTrue(torch.equal(p[a],q[a]))
        self.assertTrue(torch.equal(c.law(l,a)*d,c.law(l,u)*v))
        track, hist, _ = n.fit(init,table,known,[False,True],"cpu",steps=17)
        setup = [(11,"state","reached",8.),(12,"state","exact",8.)]
        recipes,actual = n.refine.refine(init,table,setup,.003,"cpu",ages=(0,17))
        np.testing.assert_allclose(hist, actual[:-1, [1,0,2]], rtol=1e-6, atol=1e-7)
        for lhs,rhs in zip(track,recipes[-1]):
            torch.testing.assert_close(lhs,rhs)

    def test_selection(self):
        first = np.array([[0,0,1,1,0],[0,0,0,0,0]])
        second = np.array([[5,0,0,0,7],[0,0,0,0,0]])
        menus = n.record(90,first,second)
        np.testing.assert_array_equal(menus["neighbour"],
                                      [[0,1,1,1,0],[0,0,0,0,1]])
        self.assertEqual(menus["random"].sum(),4)
        for tag in ("random","neighbour"):
            np.testing.assert_array_equal(menus[tag],n.record(90,first,1*(second>0))[tag])
            np.testing.assert_array_equal(menus[tag],n.record(90,first,second[::-1])[tag])
