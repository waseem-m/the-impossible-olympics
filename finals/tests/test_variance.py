import unittest
import numpy as np
import torch as th
from arena import Race
from variance import gradients, trace, collect
from learning import build

class GradientTest(unittest.TestCase):
    def test_trace(self):
        assert trace([[9,3],[9,3],[9,3]])==0
        assert trace([[0,1],[1,2],[2,3]])==2

    def test_alignment(self):
        m=build("Jolt",131,"Baseline",.003,None)
        p=m.policy
        envs=[Race("Jolt",1111,i) for i in range(6)]
        o,u,r,v=collect(p,envs)
        g,r2,e2=gradients(p,o,u,r,v*0)
        np.testing.assert_array_equal(g[0],g[1])
        np.testing.assert_allclose(r2,e2)
        # Perfect residuals produce zero gradient in this algebra check only.
        ret=th.flip(th.cumsum(th.flip(r,(0,)),0),(0,))
        g,r2,e2=gradients(p,o,u,r,ret)
        assert not g[1].any() and e2==0 and g[0].any()
        assert all(p.grad is None for p in m.policy.parameters())
        assert len(g[1])==21*64+64+64*64+64+64*6+6+6
        m.env.close()
        for e in envs:
            e.close()
