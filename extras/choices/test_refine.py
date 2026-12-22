import unittest

import numpy as np
import torch
from choices import core as c, refine as f


class Feedback(unittest.TestCase):
    def test_teacher_and_selection(self):
        g = torch.Generator().manual_seed(16)
        l = torch.randn(4,3,20,generator=g,requires_grad=True)
        alive = torch.arange(20)<torch.tensor([0,7,20])[:,None]
        d = torch.randn(3,21,generator=g)
        hard,reach,greedy = [torch.arange(4)[:,None,None]==i for i in (1,2,3)]
        temp = torch.full((4,1,1),8.)
        target,w = f.targets(l,alive,d,temp,hard,reach,greedy)
        self.assertFalse(target.requires_grad or w.requires_grad)
        self.assertTrue((w[:,0]==0).all())
        torch.testing.assert_close(w.sum((1,2)),torch.ones(4))
        reference = c.advice(l,alive,d,temp[:,0,0])
        torch.testing.assert_close(target[[0,2]],reference[[0,2]])
        labels,before = c.hindsight(alive,d)
        torch.testing.assert_close(target[1],labels)
        self.assertTrue(torch.equal(w[1]>0,before))
        self.assertTrue((w[2,2,1:]<w[2,2,:-1]).all())
        for i in range(len(d)):
            for t in range(int(alive[i].sum())):
                nxt = next((j for j in range(t+1,20) if alive[i,j] and l[3,i,j]>0),20)
                p = torch.sigmoid(l[3,i,t]+(d[i,nxt]-d[i,t])/8)
                torch.testing.assert_close(p,target[3,i,t])

    def test_reproduce_first_pilot(self):
        r = np.random.default_rng(22)
        active = np.arange(20)<np.array([20,20,16,0])[:,None]
        races = c.Races(np.arange(4),r.random((4,21)),active,r.normal(size=(4,20,7)))
        old = [(10,"state","soft",8.),(77,"clock","exact",1.),(17,"state","hard",1.)]
        fresh = [(10,"state","advice",8.),(77,"clock","exact",1.),(17,"state","winner",1.)]
        w,log = c.fit(races,old,10,.001,"cpu")
        initial = c.bundle([s for s,*_ in old],"cpu")
        snapshots,curve = f.refine(initial,races,fresh,.001,"cpu",(0,8,10))
        for p,a,b,t in zip(initial,snapshots[0],snapshots[-1],w):
            torch.testing.assert_close(p,a,atol=0,rtol=0)
            torch.testing.assert_close(b,t,atol=1e-5,rtol=1e-4)
        np.testing.assert_allclose(curve[:10],log,atol=1e-5,rtol=1e-4)
