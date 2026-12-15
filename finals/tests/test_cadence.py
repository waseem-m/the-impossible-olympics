from pathlib import Path
from tempfile import TemporaryDirectory
import torch as th
import numpy as np
import unittest
from cadence import signals, train
from learning import run
from batch import instantiate, read


class TestCadence(unittest.TestCase):
    def test_bootstrap(self):
        r=th.tensor([[2.],[3.]])
        v=th.tensor([[1.],[2.]],requires_grad=True)
        for tail in (0.,4.):
            a,y=signals(r,v,th.tensor([tail],requires_grad=True))
            assert not a.requires_grad and not y.requires_grad
            th.testing.assert_close(a,th.tensor([[3.],[1.+tail]]))
            th.testing.assert_close(y,th.tensor([[4.],[3.+tail]]))

    def test_updates(self):
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            train(d/"short",37,.001,2)
            run(d/"long","Jolt",37,"TD",.001,None,2)
            a=read(d/"short/done.json")
            b=read(d/"long/done.json")
            for key in ("poses","worlds","initial_worlds"):
                assert a[key]==b[key]
            assert a["final"]!=b["final"]
            x=instantiate(d/"short",2)
            assert th.isfinite(x.log_std).all()
            np.testing.assert_array_equal(np.load(d/"short/first.npz")["z"][0],np.load(d/"long/sample.npz")["z"][0])
