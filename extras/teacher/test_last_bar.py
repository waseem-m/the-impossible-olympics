import unittest

import numpy as np
import torch

from teacher import last_bar as lb


class LastBarTests(unittest.TestCase):
    def test_clocks(self):
        for cut in lb.CUTS:
            y = [lb.arrived(np.r_[np.zeros(17),np.float32(max(.5,1-i/1500.))],cut)
                 for i in range(1500)]
            self.assertEqual(y,[False]*cut+[True]*(1500-cut))

    def test_past_only(self):
        self.assertEqual(set(lb.archive()),set(lb.NETWORK))
        self.assertEqual(len(lb.PATHS),16)
        self.assertTrue(all(int(k)<=960 for k in lb.AGES))
        for key,value in lb.archive()["parameters"].items():
            torch.testing.assert_close(value,sum(lb.archive()[k][key] for k in lb.AGES[:3])/3)
        x = np.linspace(-1.,1.,413,dtype=np.float32)
        x[17] = 1.
        a = lb.old_action("960",x)
        for variant in lb.SWAPS:
            np.testing.assert_array_equal(lb.action(variant,x),a)
        x[17] = .5
        for variant,(_,m) in lb.SWAPS.items():
            np.testing.assert_array_equal(lb.action(variant,x),lb.old_action(m,x))

    def test_credit(self):
        def finish(ok,prefix,t):
            return dict(success=ok,prefix=prefix,stop=t)
        entries = [finish(0,1,100),finish(0,2,200),finish(1,3,300),finish(1,3,250)]
        self.assertEqual(sorted(entries,key=lb.rank),entries[::-1])
        # A failed crossing does not win because it fell a little later.
        self.assertEqual(lb.rank(finish(0,2,250)),lb.rank(finish(0,2,350)))

    def test_safety_of_transition(self):
        n = 505
        x = np.zeros((n,413),np.float32)
        x[:,17] = 1.-np.arange(n)/1500.
        q = np.zeros((4*n+1,9))
        u = np.zeros((n,6))
        altered = u.copy()
        altered[500] = 1.
        lb.same_prefix((q,x,u),(q,x,altered),500)
        altered[499] = .1
        with self.assertRaises(AssertionError):
            lb.same_prefix((q,x,u),(q,x,altered),500)
        changed = q.copy()
        changed[2000,0] = 1.e-13
        with self.assertRaises(AssertionError):
            lb.same_prefix((q,x,u),(changed,x,u),500)
