import unittest

import numpy as np

from choices import outcomes as o, core as c


class Check(unittest.TestCase):
    def test_pairs(self):
        a = np.array([[2., 4., 9.], [4., 4., 8.]])
        b = np.array([[3., 8., 4.], [1., 4., 7.]])
        score = o.compare(a,b)
        self.assertEqual((score["win"],score["tie"],score["loss"]),(2,1,3))
        self.assertAlmostEqual(score["benefit"],-4./6.)

    def test_crossed(self):
        a = np.array([[4.,0.,0.],[1.,3.,8.]])
        b = 6.-a
        paired = o.bootstrap([a,b],draws=64,seed=47)
        rng = np.random.default_rng(47)
        seeds = rng.multinomial(2,[.5,.5],size=64)
        starts = rng.multinomial(3,[1./3]*3,size=64)
        for i,(s,k) in enumerate(zip(seeds,starts)):
            x = np.repeat(np.repeat(a,s,axis=0),k,axis=1)
            self.assertEqual(paired[i,0],x.mean())
        np.testing.assert_allclose(paired.sum(1),6.)

    def test_decisions(self):
        ref = np.zeros((12,24))
        outs = o.primary(dict(parent=ref+1.,extra320=ref,exact=ref-1.,reached=ref),256)
        self.assertEqual([x["verdict"] for x in outs],["gain","uncertain","loss"])
        self.assertEqual(outs[0]["other_eight"],1.)

    def test_future_unreachable(self):
        live = np.array([[True,False],[False,False]])
        cost = np.array([[4.,0.,8.],[0.,0.,9.]])
        table = c.Races(np.arange(2),cost,live,None)
        picks,ex,cal = o.times("oracle",{},{"seeds":[1,2]},table)
        np.testing.assert_array_equal(picks,[[0,2],[0,2]])
        np.testing.assert_array_equal(ex,[[4.,9.],[4.,9.]])
        np.testing.assert_array_equal(ex,cal)
