"""Timing distribution memory and branch isolation for the two-opponent screen."""
import unittest

import numpy as np
import torch

from choices import core as c, second as s


class MemoryTest(unittest.TestCase):
    def test_kl_of_stopping_times(self):
        g = torch.Generator().manual_seed(53)
        logits = torch.randn((4,11,c.N),generator=g,dtype=torch.float64)
        other = torch.randn(logits.shape,generator=g,dtype=torch.float64,requires_grad=True)
        alive = torch.arange(c.N)[None,:]<torch.arange(0,22,2)[:,None]
        first,second = [c.law(t,alive) for t in (logits,other)]
        positive = first>0
        terms = torch.zeros_like(first)
        terms[positive] = first[positive]*(first[positive].log()-second[positive].log())
        direct = terms.sum(-1).mean(1)
        indirect = s.teacher_kl(other,logits,s.waiting(logits,alive))
        torch.testing.assert_close(indirect,direct,rtol=0,atol=2e-14)
        a = torch.autograd.grad(direct.sum(),other)[0]
        b = torch.autograd.grad(indirect.sum(),other)[0]
        torch.testing.assert_close(a,b,rtol=0,atol=8e-16)
        self.assertEqual(float(b[:,0].abs().max()),0.)

    def test_no_change_at_parent(self):
        x = torch.linspace(-50.,50.,160).reshape(2,4,20)
        active = torch.ones(4,c.N,dtype=torch.bool)
        current = x.clone().requires_grad_()
        kl = s.teacher_kl(current,x,s.waiting(x,active))
        self.assertEqual(float(kl.detach().abs().max()),0.)
        kl.sum().backward()
        self.assertLess(float(current.grad.abs().max()),1e-7)

    def test_old_distances_only_affect_mixed_gradients(self):
        rng = np.random.default_rng(8234)
        def example():
            return c.Races(np.arange(10),rng.normal(28,12,(10,21)),np.ones((10,20),bool),
                           rng.normal(size=(10,20,7)).astype(np.float32))
        old,new = example(),example()
        recipes = s.methods((7101,))
        src = [p.detach() for p in c.bundle([7101]*len(recipes),"cpu")]
        # The core bundle deduplicates seed values when constructing its parameters.
        src = [p[:1].repeat(len(recipes),*([1]*(p.ndim-1))) for p in src]
        def train():
            return s.optimize(src,recipes,[old,new],"cpu",(0,10))[0][-1]
        one = train()
        old.costs[:] = old.costs[:,::-1].copy()
        two = train()
        for i,(_,method,_) in enumerate(recipes):
            unchanged = all(torch.equal(a[i],b[i]) for a,b in zip(one,two,strict=True))
            self.assertEqual(unchanged,method!="mixed")

    def test_key_fence(self):
        (old,new),practice,_,_ = s.data()
        np.testing.assert_array_equal(old.keys,np.arange(371000,371192))
        np.testing.assert_array_equal(new.keys,np.arange(372000,372192))
        for h in practice.values():
            np.testing.assert_array_equal(h.keys,np.arange(372192,372256))
