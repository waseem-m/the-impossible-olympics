import unittest
import numpy as np
from walk import Walk, environment, effective_rate
from windows import settings

class Rollouts(unittest.TestCase):
    def test_equal_physics(self):
        for _,cfg in settings():
            e,w=Walk(True),environment(cfg)
            a,_=e.reset(seed=220)
            b,_=w.reset(seed=220)
            for u in np.random.default_rng(32).uniform(-1,1,(300,6)):
                np.testing.assert_array_equal(a,b)
                a,r,end,_,_=e.step(u)
                b,s,finished,_,_=w.step(u)
                assert finished==end and s==.1*r
                if end:
                    break
            assert effective_rate(cfg,512)==.00018
            assert effective_rate(cfg,2048)==.000018
            e.close()
            w.close()
