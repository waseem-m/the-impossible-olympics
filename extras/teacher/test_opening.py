"""Timing edges, independent batches, deterministic promotion and rejected shortcuts."""
import unittest
import numpy as np
import torch

from teacher import opening as a, opening_test as b


class Opening(unittest.TestCase):
    def test_population_criteria(self):
        def times(order):
            return np.array(order).reshape(1,2,3)
        half = times([30,30,30,30,30,30])
        kick = times([31,31,31,31,6001,6001])
        data = {"half":half, "kick":kick, **{k:half.copy() for k in b.CANDIDATES}}
        self.assertFalse(any(z["promoted"] for z in b.promotion(data)))
        data["blend-250"] = times([12,6001,6001,12,12,12])
        # Net wins over Half, yet one course loses two finishes.
        self.assertFalse(any(z["promoted"] for z in b.promotion(data)))
        for tag in ("blend-250","copy-500","learn-688","learn-500"):
            data[tag] = times([11,11,11,11,11,11])
        self.assertEqual([v["method"] for v in b.promotion(data) if v["promoted"]],["learn-500"])

    def test_full_coverage(self):
        self.assertEqual(len(b.listing(True,None)),17)
        for winner,n in ((None,14),("learn-500",39)):
            items = b.listing(False,winner)
            self.assertEqual(len(set(items)),n)
            self.assertTrue(all(k in a.o.SETS for name,k in items if name=="kick"))

    def test_boundaries(self):
        early = a.r.weights("early")
        w = {k:v.detach().clone() for k,v in early.items()}
        w[a.r.KEYS[-1]].fill_(-200.)
        pool = {("learn",1):w}
        kick = {k:v.detach().clone() for k,v in w.items()}
        kick[a.r.KEYS[-1]].fill_(200.)
        pool["kick",1] = kick
        for tick in a.TICKS:
            for j in (0,tick-1,tick,687,688,749,750,1250):
                x = np.zeros(413,np.float32)
                x[17] = max(.5,1.-j/1500.)
                u = b.choose(x,f"learn-{tick}",1,pool)
                target = w if j<tick else early if j<688 else kick
                np.testing.assert_array_equal(u,a.r.motor(target,x))

    def test_sampling_and_isolation(self):
        v = a.sampling([3,7,21],8)
        self.assertEqual(v.shape,(1024,256))
        self.assertTrue((v>=0).all() and (v<31).all())
        np.testing.assert_allclose(np.bincount(np.digitize(v.ravel(),[3,10]))/v.size,1/3,atol=.004)
        x = torch.rand((24,419),generator=torch.Generator().manual_seed(123))
        ids = torch.randint(24,(6,2,256),generator=torch.Generator().manual_seed(124))
        both,_ = a.optimize(x,ids)
        for j in (0,1):
            one,_ = a.optimize(x,ids[:,j:j+1])
            for u,z in zip(one[0],both[j],strict=True):
                torch.testing.assert_close(u,z,atol=1.e-6,rtol=0.)
        self.assertFalse(torch.equal(*[h[1] for h in both]))

    def test_reject_prefix_perturbations(self):
        q = np.zeros((41,9))
        x = np.zeros((10,413))
        u = np.zeros((10,6))
        tape = q,x,u
        r = q.copy()
        r[32,8] += 1.e-9
        with self.assertRaises(AssertionError):
            b.before(tape,(r,x,u),8)
        self.assertEqual(b.before(tape,(r,x,u),7),7)


if __name__=="__main__":
    unittest.main()
