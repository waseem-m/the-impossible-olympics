from unittest import TestCase
from correction.archive_fixture import published

import numpy as np

from clinic import replicate as r


class Pairs(TestCase):
    def test_registered_block(self):
        self.assertEqual(r.pairs.PEERS,tuple(range(3305,3317)))
        self.assertEqual(r.pairs.STARTS,range(430000,430048))
        self.assertTrue(set(r.pairs.STARTS).isdisjoint(r.ap.STARTS))
        self.assertTrue(set(r.NATIVE)<set(r.pairs.ARMS))
        for _,_,label in [(s,m,r.ad.start(s,m,0)) for s in r.pairs.PEERS for m in range(1,33)]:
            self.assertGreaterEqual(label,10_000_000)

    def test_contrasts(self):
        zero = np.zeros((12,48),dtype=np.uint8)
        one = zero+1
        x = zero.copy()
        x[0] = 1
        scores = r.pair_stats({"frozen":zero,"demo-original":one,"demo-preview":x,"query-original":zero})
        self.assertEqual(scores[0]["same"],12)
        self.assertEqual(scores[1]["lower"],-100.)
        self.assertEqual(scores[1]["upper"],-100.)
        self.assertEqual(scores[1]["lost"],576)
        self.assertEqual(scores[2]["worse"],11)
        self.assertEqual(scores[2]["same"],1)

    def test_resample_both_axes(self):
        x = np.array([[2.,4.,1.],[7.,-2.,3.]])
        rng = np.random.default_rng(643322)
        u = rng.multinomial(2,[.5]*2,100)
        v = rng.multinomial(3,[1/3]*3,100)
        direct = [np.repeat(np.repeat(x,i,axis=0),j,axis=1).mean() for i,j in zip(u,v)]
        observed = r.intervals([x,-x],100)
        np.testing.assert_allclose(observed[:,0],np.quantile(direct,[1/120,119/120]))
        np.testing.assert_allclose(observed[:,0],-observed[::-1,1])

    @published()
    def test_reference_integrity(self):
        source = r.BASE/"adviser"
        rows = r.check(source,"adviser")
        r.verify_repeat(source,rows,source/"verdicts")
        student = "query-original"
        table = r.summarize("adviser",rows)["overall"]
        self.assertEqual(len(rows),1224)
        self.assertEqual(next(m["legal"] for m in table if m["arm"]==student and m["round"]==32),41)
        self.assertEqual(next(m["starts"] for m in table if m["arm"]=="Spring"),24)
