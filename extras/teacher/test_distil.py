import unittest

import numpy as np
import torch

from teacher import archive as a, distil as d


class Fitting(unittest.TestCase):
    def test_hinge(self):
        x = torch.tensor([[[2.,-2.,1.5,-1.5,0.,.1]]],requires_grad=True)
        label = torch.tensor([[[1.,-1.,.95,1.,-1.,.1]]])
        got = d.discrepancy(x,label)
        got.backward()
        self.assertAlmostEqual(float(got.item()),(.55**2+2.5**2+1)/6,places=6)
        torch.testing.assert_close(x.grad,torch.tensor([[[0.,0.,.55,-2.5,1.,0.]]])/3)

    def test_sampling(self):
        quantile = np.random.default_rng(55).random((10,256))
        pools = {k:np.arange(i*10,i*10+10) for i,k in enumerate(("best","clip","stand","recover","run"))}
        ix = d.sample(pools,quantile,d.SETS["school-clips"])
        for row in ix:
            np.testing.assert_array_equal(np.bincount(row//10),[64,64,42,43,43])
        self.assertIsNone(d.sample({"win":np.array([])},quantile,d.SETS["winners"]))
        np.testing.assert_array_equal(ix[:,:64],d.sample(pools,quantile,d.SETS["best"])[:,:64])

    def test_consecutive_clips(self):
        bars = [{"jump":True,"x":4.4,"bar":1,"check":21},{"jump":False},
                {"jump":True,"x":8.4,"bar":3,"check":40}]
        x = np.arange(10,dtype=float)
        np.testing.assert_array_equal(a.highlights(x,bars),[0,0,0,1,1,1,0,0,0,0])
        self.assertFalse(a.highlights(x,[{"jump":False}]).any())

    def test_batched_gradients(self):
        gen = torch.Generator().manual_seed(355)
        rng = np.random.default_rng(53)
        inputs = rng.normal(size=(150,70)).astype("f")
        inputs[:,64:] = inputs[:,64:].clip(-1,1)
        w = [torch.randn((2,*shape),generator=gen)*.1 for shape in d.SHAPES]
        # Make one actor's loss norm much larger than its neighbour's.
        w[-1][1].mul_(100)
        indices = rng.integers(150,size=(6,2,256))
        group,curve = d.fit(inputs,indices,w,"cpu",[2,6])
        for idx in range(2):
            select = slice(idx,idx+1)
            single,log = d.fit(inputs,indices[:,select],[x[select] for x in w],"cpu",[2,6])
            np.testing.assert_allclose(log[:,:,0],curve[:,:,idx],rtol=1e-4,atol=2e-5)
            for fitted,sub in zip(group,single):
                for x,y in zip(fitted,sub):
                    torch.testing.assert_close(x[select],y,rtol=1e-4,atol=2e-5)
