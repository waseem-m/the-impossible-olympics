from unittest import TestCase

import numpy as np
import torch
from torch.distributions import Normal,kl_divergence

from teacher import proximal as p, relay as r


class Law(TestCase):
    def test_forward_kl(self):
        x = torch.randn((13,413),generator=torch.Generator().manual_seed(55))
        teacher = r.weights("early")
        a = r.raw(teacher,x)
        b = r.raw(r.weights("late"),x)
        current = (teacher["log_std"]+.3).requires_grad_()
        loss = p.forward_kl(teacher,b,x,current)
        reference = kl_divergence(Normal(a,teacher["log_std"].exp()),Normal(b,current.exp())).sum(1)
        torch.testing.assert_close(loss,reference,rtol=2e-5,atol=1e-6)
        grad = torch.autograd.grad(loss.sum(),current)[0]
        known = torch.autograd.grad(reference.sum(),current)[0]
        torch.testing.assert_close(grad,known,rtol=1.e-5,atol=1.e-5)
        self.assertTrue((loss>=0.).all())
        self.assertTrue((p.forward_kl(teacher,a,x,teacher["log_std"])==0.).all())

    def test_differentiable_ratio(self):
        kl = torch.tensor([6.,1.])
        rho = torch.tensor([.6,1.5],requires_grad=True)
        plain,chained = p.auxiliary(kl,rho,.16)
        self.assertEqual(plain.item(),3.5)
        self.assertAlmostEqual(chained.item(),(6*.84+1.5)/2,places=5)
        np.testing.assert_array_equal(torch.autograd.grad(chained,rho)[0].numpy(),[0.,.5])

    def test_clock_policy(self):
        gen = np.random.default_rng(14473)
        for label,(first,t) in r.CUES.items():
            x = gen.normal(size=413).astype("f")
            for j in (t-1,t,t+1,1125):
                x[17] = max(.5,1.-j/1500)
                expected = first if j<t else next(k for k in r.NAMES if k!=first)
                np.testing.assert_array_equal(r.decision(label,x),r.decision(expected,x))

    def test_native_sensor_alignment(self):
        # Full episode from training, with both independently advanced environments.
        e = p.Phase(p.SEED,0)
        x,_ = e.reset()
        key = p.initial(p.SEED,0,0)
        ref,(q,states,actions) = r.race(key,"race",lambda z:r.decision("early",z),record=True)
        i = 0
        while True:
            np.testing.assert_array_equal(x,states[i])
            x,_,end,cut,_ = e.step(actions[i])
            self.assertFalse(cut)
            i += 1
            if end:
                break
        self.assertEqual(i,ref["steps"])
        np.testing.assert_array_equal(q,e.body.trace[:e.body.stop+1])

    def test_double_failure(self):
        runs = []
        for task in r.TASKS:
            for k in range(3):
                for name in ("early","late"):
                    alive = k==1 or k==0 and name=="late"
                    runs.append(dict(key=k,method=name,skill=task,success=alive,
                                     stop=3120 if name=="early" else 3300,
                                     prefix=3 if alive else 2,hit=-1,fall=-1))
        result = r.summarize(runs,("early","late"))
        self.assertEqual(tuple(result[1][k] for k in ("wins","losses","ties","both_failed")),(1,1,0,1))
        self.assertEqual(result[2]["passes"],2)
