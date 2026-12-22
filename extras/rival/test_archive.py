import unittest
import numpy as np

from rival import archive as a,evaluate as ev,game as g,track as t,validation as v


class Archive(unittest.TestCase):
    def test_independent_crossed(self):
        rng = np.random.default_rng(82)
        values = rng.normal(size=(87,t.COUNT))
        actions = rng.integers(t.COUNT,size=(4,len(values)))
        actions[0] = 5
        got = v.independent(values,actions,7,669)
        expected = ev.cross_boot(values,actions,7,669)
        np.testing.assert_allclose(got,expected,atol=1e-12,rtol=0.)

    def test_first_rival(self):
        p = a.table(a.ARCHIVE,"leg","practice")
        for mode in g.MODES:
            actor = a.rule(mode=mode)
            choice = g.assign(p,mode,actor)
            subset = g.Timing(p,mode)
            for i in (0,7,17,121,241):
                obs,_ = subset.reset(options={"index":i})
                while not subset.done:
                    obs,reward,_,_,info = subset.step(int(actor(obs)))
                self.assertEqual(info["time_index"],choice[i])
                self.assertEqual(reward,-p.outcomes[i,choice[i],0]/20.)
            np.testing.assert_array_equal(v.frequencies(p,choice)[0],g.point(p,choice))
        self.assertRaises(ValueError,a.rule,7000)


if __name__=="__main__":
    unittest.main()
