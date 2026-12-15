"""Development-only checks of timing, paired perturbations and persistent support."""
import unittest
import numpy as np
from actors import actor
from walk import trial,REF
from reliability import Guard,lead_changes


class Persistence(unittest.TestCase):
    def test_missing_breaks_run(self):
        r,l,u=(.1,.1,.099),(-.1,.05,.1),(1,.1,.11)
        short=[r]*4+[l]*2+[u]+[l]*3
        self.assertEqual(lead_changes(short,1),1)
        self.assertEqual(lead_changes(short,4),0)
        self.assertEqual(lead_changes(short+[l],4),1)
        self.assertEqual(lead_changes(short+[l]+[u]+[r]*5,4),2)
        self.assertEqual(lead_changes(short+[l]+[u]+[r]*5,8),0)
        self.assertEqual(lead_changes([],8),0)

    def test_clock_without_mixing_the_last_window(self):
        r,l=(.1,.1,0.),(-.1,0.,.1)
        t=[r]*4+[l]*4+[r]*8
        self.assertEqual(lead_changes(t,4),2)
        self.assertEqual(lead_changes(t[1:],4),1)

    def test_guard(self):
        policy=actor(REF/'alternating.pt')
        cfg=dict(survival=1.)
        key=81003
        a=trial(policy,cfg,key)
        env=Guard(cfg,1)
        b=trial(policy,cfg,key,custom_env=env)
        self.assertEqual(a,b)
        self.assertEqual(lead_changes(env.log,1),a['changes'])
        self.assertEqual(lead_changes(env.log,4),a['sustained'])
        self.assertEqual(lead_changes(env.log[1875:],1),a['late'])
        for g in (2,4):
            q=Guard(cfg,g)
            q.reset(seed=101)
            z=Guard(cfg,1)
            z.reset(seed=101)
            self.assertNotEqual(q.start,z.start)
            self.assertEqual(q.direction,z.direction)
            np.testing.assert_allclose(q.data.qpos-q.model.qpos0,
                                       g*(z.data.qpos-z.model.qpos0),rtol=0,atol=1e-15)
            q.close()
            z.close()
