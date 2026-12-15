"""Checks for the six matched stride continuations."""
import json
import unittest
import numpy as np
from running import Run
from practice import ROOT

CFG=json.loads((ROOT/"design/cadence.json").read_text())


class Distance(unittest.TestCase):
    def test_windows(self):
        self.assertEqual(len(CFG),6)
        for name,cfg in CFG.items():
            e=Run(cfg)
            e.reset(options=dict(key=90102,first=.12,height="high"))
            real=e.bars[0][0]
            x=cfg["preview_extent"]
            for gap in (9.21,9.19,8.1,6.41,6.39,3.61,3.59,.64):
                e.data.qpos[0]=e.x0+real-gap
                e.cue=.12
                a=e.obs()
                e.cue=.40
                b=e.obs()
                extra=b[e.before_width:].reshape(8,18)
                if 3.6<gap<x:
                    np.testing.assert_array_equal(a,b)
                    self.assertAlmostEqual(extra[:,-1].sum(),1.,places=6)
                    weights=extra[:,-1]
                    self.assertLessEqual(np.count_nonzero(weights),2)
                    width=.4 if x==6.4 else .8
                    self.assertAlmostEqual(3.6+weights@np.arange(8)*width,gap,places=5)
                    np.testing.assert_allclose(extra[:,:17],weights[:,None]*a[None,:17])
                else:
                    self.assertFalse(extra.any())
                self.assertEqual(not np.array_equal(a,b),gap<3.6)
            e.close()

    def test_penalty_only_on_first_forward_crossing(self):
        e=Run(CFG["cadence/longCost"])
        for vz,expected in [(-1.,-1200.),(-.52,-1200.*np.exp(-.5)),(-1.48,-1200.*np.exp(-.5))]:
            e.reset(options=dict(key=90101,first=.12,height="high"))
            wall=e.bars[0][0]-3.6
            e.data.qvel[1]=vz
            e.data.qpos[0]=e.x0+wall-.03
            self.assertEqual(e.entry_reward(0,wall+.03),0.)
            e.data.qpos[0]=e.x0+wall+.03
            self.assertAlmostEqual(e.entry_reward(0,wall-.03),expected)
            self.assertEqual(e.entry_reward(0,wall-.03),0.)
        e.close()

    def test_absent_and_invalid_ranges(self):
        for c in (dict(task="walk",preview_extent=3.6),dict(task="walk",entry_risk=2),
                  dict(CFG["cadence/long"],preview_extent=15)):
            with self.assertRaises(AssertionError):
                Run(c)
        a,b=Run(CFG["cadence/off"]),Run(CFG["cadence/long"])
        for e in (a,b):
            e.reset(seed=75109)
        self.assertEqual(a.bars,b.bars)
        for n in range(23):
            u=np.ones(6,dtype=np.float32)*np.sin(n)*.15
            o,r,*_=a.step(u)
            other,s,*_=b.step(u)
            np.testing.assert_array_equal(o[:a.before_width],other[:b.before_width])
            np.testing.assert_array_equal(a.data.qpos,b.data.qpos)
            self.assertEqual(r,s)


if __name__=="__main__":
    unittest.main()

