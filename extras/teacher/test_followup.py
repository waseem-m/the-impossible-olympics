"""Shape- and sign-sensitive checks for the locked confirmations."""
import unittest

import numpy as np
import torch

from teacher import assembled as a,paired,overtime as o,finish as f,relay as r


class TestFollowup(unittest.TestCase):
    def test_crossed_replay(self):
        table = np.arange(24,dtype=float).reshape(2,3,4)
        table[0,1,2] *= -6.
        j = [[0,0,2],[1,1,1]]
        k = [[1,3,0,2],[3,2,2,3]]
        rows = np.array([np.bincount(indices,minlength=3) for indices in j])
        columns = np.array([np.bincount(indices,minlength=4) for indices in k])
        target = np.array([table[:,u,:][:,:,v].mean((1,2)) for u,v in zip(j,k,strict=True)])
        np.testing.assert_allclose(paired.weighted(table,rows,columns),target)
        signs = paired.intervals([table[0],-table[0]],1021,887,.025)
        self.assertAlmostEqual(signs[0]["lower"],-signs[1]["upper"])
        self.assertAlmostEqual(signs[0]["upper"],-signs[1]["lower"])
        self.assertAlmostEqual(signs[0]["estimate"],table[0].mean())

    def test_joint_requires_same_student_and_start(self):
        x = np.array([[1,0],[0,1]],dtype=bool)
        y = np.array([[1,1],[0,0]],dtype=bool)
        checks = a.joint(dict(stand=x,race=y,run=~x,recover=y))
        self.assertEqual(checks["stand_race"].sum(),1)
        self.assertEqual(checks["all_four"].sum(),0)
        self.assertEqual(a.joint(dict(stand=x,race=~x,run=y,recover=x))["stand_race"].sum(),0)

    def test_different_inputs(self):
        train = [set(o.practice(s)) for s in o.SETS]
        self.assertEqual(len(set.union(*train)),8*24)
        assert not set.union(*train).intersection(r.TRAIN)
        self.assertTrue(set(o.KEYS).isdisjoint(a.a.GRADES))
        self.assertTrue(set(r.CHECK).isdisjoint(o.KEYS))
        self.assertTrue(set(o.g.TEST).isdisjoint(o.KEYS))

    def test_transfer(self):
        parent = f.initial()
        pupil = o.transplant()
        assert all(torch.equal(x,y) for x,y in zip(parent,pupil[:6],strict=True))
        assert not torch.equal(parent[-1],pupil[-1])
        result = o.gain(pupil,2.)
        for i in range(2):
            torch.testing.assert_close(result[6+i],2*pupil[6+i]-parent[4+i])
        torch.testing.assert_close(result[0],parent[0])

    def test_screen(self):
        comparisons = []
        for tag,n,net in ((o.FIT,21,1),("gain-1.25",21,2),("gain-1.5",20,3),
                          ("gain-2",22,2),("gain-3",22,2)):
            for _ in r.TASKS:
                comparisons.append(dict(method=tag,reference="early-688",legal=n,
                                        reference_legal=21,wins=4+net,losses=4))
        chosen = o.selection(comparisons)
        self.assertEqual([v["eligible"] for v in chosen],[1,0,1,1])
        self.assertEqual([v["choose"] for v in chosen],[0,0,1,0])
        for v in comparisons:
            v["wins"] = 3
        self.assertFalse(any(v["choose"] for v in o.selection(comparisons)))


if __name__=="__main__":
    unittest.main()
