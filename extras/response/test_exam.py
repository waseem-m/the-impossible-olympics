"""Look for asymmetries, bad axes and hidden future or clean-run dependencies."""
import unittest
import numpy as np
from response import exam as v, uninterrupted as u, learn as m, games as g


class Criteria(unittest.TestCase):
    def test_never_read(self):
        row = u.no_warning(378806,lambda _:self.fail("No warning"))
        self.assertEqual(row["consulted"],0)
        self.assertGreater(row["steps"],0)

    def test_constant_and_choice(self):
        data = np.array([[[8.,3.,4.,5.,6.,1.],[4.,9.,4.,0.,2.,3.]],
                         [[8.,9.,4.,5.,6.,1.],[3.,1.,11.,0.,2.,3.]]])
        self.assertEqual(v.constants(dict(metres=data)),[0,2])
        table = dict(metres=data,alive=data*.5,recovery=1-data,lag=np.zeros_like(data))
        key = ("permuted","responsive","soft")
        selected,logs = v.results(table,{key:np.array([[1,0],[3,4]])})
        np.testing.assert_array_equal(selected[key]["metres"],[[9,3],[5,2]])
        self.assertEqual(logs["measures"][0]["metres"],4.75)
        self.assertEqual(logs["measures"][0]["gain"],-.75)
        self.assertEqual([r["n"] for r in logs["decisions"]],[1,1,0,1,1,0])

    def test_sampling(self):
        plan,_ = g.design("exam")
        idx = v.grouping(plan)
        self.assertEqual(idx[5,1,0],11)
        rng = np.random.default_rng(73)
        delta = rng.normal(size=(3,8,480))
        draws = v.bootstrap(delta,idx,7)
        rng = np.random.default_rng(57040)
        pairs = rng.integers(0,6,(7,6))
        keys = rng.integers(0,40,(7,6,2,40))
        fit = rng.integers(0,8,(7,8))
        for j in range(7):
            # Independent extraction by the known pattern of interleaved opponent assignments.
            starts = [int(12*k+2*p+f) for z,p in enumerate(pairs[j])
                      for f in range(2) for k in keys[j,z,f]]
            expected = delta[:,fit[j]][:,:,starts].mean(axis=(1,2))
            np.testing.assert_allclose(expected,draws[j],atol=1.e-12)

    def test_gaps(self):
        plan,_ = g.design("exam")
        speeds = np.zeros((8,len(plan)))
        speeds[:,12] = 10
        speeds[:,17] = -11
        speeds[1:,0] = -34
        values = {("responsive","responsive","soft"):{"metres":speeds},
                  ("responsive","control","wait-0.0"):{"metres":np.zeros((1,len(plan)))}}
        self.assertEqual([i["key"] for i in v.film(values,plan)],[380012,380017])
        for a in ("responsive","permuted"):
            for p in ("responsive","permuted"):
                for k in (*m.TYPES,"training-constant"):
                    values.setdefault((a,p,k),{"metres":np.zeros_like(speeds)})
        for (_,_,_),description in values.items():
            description.update(alive=np.ones_like(description["metres"]),
                               recovery=4*description["metres"])
        rows = v.comparisons(values,plan)
        self.assertEqual(len(rows["contrasts"]),3)
        self.assertEqual(len(rows["by-opponent"]),18)
        self.assertAlmostEqual(rows["contrasts"][0]["recovery"],speeds.mean()*4)
        self.assertAlmostEqual(rows["contrasts"][1]["gain"],speeds.mean())


if __name__=="__main__":
    unittest.main()
