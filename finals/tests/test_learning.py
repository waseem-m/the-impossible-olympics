import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch as th
from learning import advantages, build, full_losses, run
from train import build as original
from protocol import starts, TIMING, SEEDS, check

class Learning(unittest.TestCase):
    def test_signals(self):
        r=th.tensor([1.,2.],requires_grad=True)
        v=th.tensor([.5,1.],requires_grad=True)
        for m,a,t in [("MC",[3.,2.],None),("Baseline",[2.5,1.],[3.,2.]),("TD",[1.5,1.],[2.,2.])]:
            signal,target=advantages(m,r,v)
            assert not signal.requires_grad and signal.tolist()==a
            assert t is None and target is None or not target.requires_grad and target.tolist()==t
        assert abs(signal[0]+.95*signal[1]-2.45)<1e-6

    def test_logs_and_gradients(self):
        m=build("Jolt",7,"TD",.003,None)
        p=m.policy
        obs=th.randn((5,21))
        samples=th.full((5,6),1.2)
        s=th.ones(5,requires_grad=True)
        target=th.ones(5,requires_grad=True)
        a,v,lp=full_losses(p,obs,samples,s,target)
        normal=p.get_distribution(obs).distribution
        th.testing.assert_close(lp,normal.log_prob(samples).sum(1))
        assert not th.allclose(lp,normal.log_prob(samples.clip(-1,1)).sum(1))
        a.backward()
        assert s.grad is None and p.action_net.weight.grad is not None and p.value_net.weight.grad is None
        p.zero_grad(set_to_none=True)
        v.backward()
        assert target.grad is None and p.action_net.weight.grad is None and p.value_net.weight.grad is not None
        m.env.close()

    def test_original(self):
        old=original("Jolt",99)
        new=build("Jolt",99,"PPO",.0003,.2)
        assert old.config["init"]==new.config["init"]
        old.env.close()
        new.env.close()

    def test_exact_continuation(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)
            args=("Jolt",19,"PPO",.0001,.1)
            a=run(path/"full",*args,4)
            run(path/"short",*args,2,keep=True)
            b=run(path/"long",*args,4,resume=path/"short")
            for key in ("poses","worlds","initial_worlds","final"):
                assert a[key]==b[key]

    def test_first_batches(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)
            batches=[]
            for m in ("PPO","MC","TD","Baseline"):
                run(path/m,"Jolt",998,m,.0003,.2 if m=="PPO" else None,1)
                batches.append(np.load(path/m/"sample.npz"))
                for item in batches[0].files:
                    np.testing.assert_array_equal(batches[0][item],batches[-1][item])
                if m=="MC":
                    z=[th.load(path/m/f"{i}.pt",weights_only=True) for i in (0,1)]
                    for key in z[0]:
                        if "value" in key:
                            assert th.equal(z[0][key],z[1][key])
                    assert not th.equal(z[0]["action_net.weight"],z[1]["action_net.weight"])

    def test_allocations(self):
        check()
        ids=[seed+i for group in SEEDS.values() for seed in group for i in (0,1000,2000)]
        ids.extend(s for key in TIMING for s,_,_ in starts(key))
        assert len(ids)==len(set(ids))
        for a1,b1 in [(a,b) for a in (True,False) for b in (True,False)]:
            assert sum((a<=68)==a1 and (b<=164)==b1 for _,a,b in starts("study"))==4
