import unittest
import numpy as np
import torch
from choices import core as c


class Core(unittest.TestCase):
    def setUp(self):
        self.l = torch.tensor(np.random.default_rng(44).normal(size=(4,5,20)))
        self.live = torch.arange(20) < torch.tensor([0,1,4,8,20])[:,None]
        self.d = torch.arange(21).mul(-2.).repeat(5,1).double()
        self.d[3] *= -1.

    def test_probabilities(self):
        prob = c.law(self.l,self.live)
        self.assertTrue(torch.allclose(prob.sum(-1),torch.ones((4,5),dtype=prob.dtype)))
        self.assertTrue((prob[:,:,:20][:,~self.live]==0).all())
        self.assertTrue((prob[:,0,-1]==1).all())
        for i in range(len(self.l)):
            for s in range(5):
                q = 1.
                for j in range(int(self.live[s].sum())):
                    p = 1/(1+np.exp(-self.l[i,s,j].item()))
                    self.assertAlmostEqual(prob[i,s,j].item(),p*q)
                    q *= 1-p
                self.assertAlmostEqual(prob[i,s,20].item(),q)

    def test_conditioning_and_sign(self):
        future = c.wait_cost(self.l,self.live,self.d)
        teach = c.advice(self.l.requires_grad_(),self.live,self.d,torch.ones(4))
        self.assertFalse(teach.requires_grad)
        for j in range(20):
            after = self.live.clone()
            after[:,:j+1] = False
            expected = (c.law(self.l,after)*self.d).sum(-1)
            torch.testing.assert_close(future[:,:,j],expected)
        self.assertTrue((teach[:,4,:]<self.l[:,4,:].sigmoid()).all())
        self.assertTrue((teach[:,3,:8]>self.l[:,3,:8].sigmoid()).all())
        alt = torch.logit(teach.clamp(1e-10,1.-1e-10))
        self.assertTrue(((c.law(alt,self.live)*self.d).sum(-1) <=
                         (c.law(self.l,self.live)*self.d).sum(-1)+1e-7).all())

    def test_ties_deadlines_and_oracle(self):
        z = torch.zeros_like(self.l)
        self.assertTrue((c.select(z,self.live)==20).all())
        z[:,:,1:] = 999.
        self.assertEqual(c.select(z,self.live)[0].tolist(),[20,20,1,1,1])
        best,active = c.hindsight(self.live,self.d)
        self.assertEqual(best.sum(-1).tolist(),[0,0,0,1,0])
        self.assertEqual(active.sum(-1).tolist(),[0,1,4,1,20])

    def test_optimizer_independence(self):
        gen = np.random.default_rng(77)
        bank = c.Races(np.arange(5),self.d.numpy(),self.live.numpy(),
                       gen.normal(size=(5,20,7)).astype("f"))
        recipes = [(12,"state","soft",2.), (13,"clock","exact",1.)]
        w,g = c.fit(bank,recipes,12,.003,"cpu")
        for i,spec in enumerate(recipes):
            alone,h = c.fit(bank,[spec],12,.003,"cpu")
            np.testing.assert_allclose(g[:,:,i],h[:,:,0],atol=8e-6,rtol=1e-4)
            for a,b in zip(w,alone):
                torch.testing.assert_close(a[i],b[0],atol=2e-5,rtol=1e-4)
        l = c.logits(w,bank.tensors(["state","clock"],"cpu")[0])
        self.assertEqual(l[1,3,0].item(),l[1,4,0].item())

    def test_gradient(self):
        x = self.l.clone().requires_grad_()
        cost = (c.law(x,self.live)*self.d).sum()
        cost.backward()
        p = x.sigmoid()*self.live
        before = torch.cat((torch.ones_like(p[:,:,:1]),(1.-p[:,:,:-1]).cumprod(-1)),-1)
        derivative = before*p*(1-p)*(self.d[None,:,:-1]-c.wait_cost(x,self.live,self.d))
        torch.testing.assert_close(x.grad,derivative)
