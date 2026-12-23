"""Use synthetic rows to isolate coverage, timing and sign conventions."""
import unittest

import numpy as np

from choices import budget_scores as bs, core as c, notebook as n, refine


class Score(unittest.TestCase):
    def test_clocks_and_histograms(self):
        nkeys = 4
        data = np.zeros((nkeys,21,11))
        data[:,:,0] = np.arange(21,dtype=float)
        data[0,:,0] *= 2.
        table = c.Races(np.arange(nkeys),data[:,:,0],np.ones((nkeys,20),bool),
                        np.zeros((nkeys,20,7)))
        # Trigger on the first reachable decision. The first row has already stopped.
        table.active[0] = False
        table.costs[0,:] = 40.
        w = c.bundle(refine.SEEDS, "cpu")
        for tensor in w:
            tensor.requires_grad_(False).zero_()
        w[5][:,1] = 4.
        detail,summary,_,index = bs.evaluate_block(table,data,{"test":w},"tiny")
        np.testing.assert_array_equal(index["test"],[[20,0,0,0]]*12)
        self.assertEqual(len(detail),12)
        self.assertEqual(summary[0]["metres"],10.)
        self.assertEqual(summary[0]["shuffled"],13.75)
        self.assertEqual(summary[0]["matching"],3.75)

    def test_orientation(self):
        values = {s:np.ones((12,5))*i for i,s in enumerate(bs.CONTROLS)}
        values.update({f"{key}-{name}":np.ones((12,5))*i-2.
                       for key in n.s.SIGNALS for i,name in enumerate(n.BOOKS)})
        x = bs.contrasts(values,"primary",draws=100)
        self.assertEqual([a["metres"] for a in x],[2.,2.,-1.,0.,0.,0.,0.])
        self.assertEqual(x[0]["lower"],2.)
        self.assertEqual(x[2]["negative"],12)
        self.assertEqual(x[2]["losses"],60)
        self.assertEqual(x[-1]["equal"],60)
        self.assertEqual(x[-1]["upper"],"")
        self.assertEqual(bs.contrasts(values,"repeat")[0]["lower"],"")
