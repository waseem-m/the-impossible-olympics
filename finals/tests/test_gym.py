import unittest
import gymnasium as gym
import numpy as np
from walker_transfer import play,inputs
from walk import environment
from steps import Supports


class WalkerTransfer(unittest.TestCase):
    def test_exact_against_training_wrappers(self):
        rng=np.random.default_rng(266)
        for cfg in [dict(),dict(scaled=True),dict(scaled=True,mult=.1,bonus=24)]:
            for source in ("walker2d.xml","walker2d_v5.xml"):
                w=environment(cfg)
                w.limit=1000
                args={} if "v5" in source else dict(xml_file=source)
                if not args:
                    w.model.geom("foot_geom").friction[0]=1.9
                with gym.make("Walker2d-v5",**args) as env:
                    np.testing.assert_array_equal(w.model.geom_friction,env.unwrapped.model.geom_friction)
                    data=play(env,lambda state:rng.uniform(-1.,1.,6).astype(np.float32),
                              cfg,29,1000,parallel=w)
                    self.assertLess(data["abs_error"],2e-5)
                w.close()

    def test_remaining_fraction(self):
        for c in (1000,2500):
            z=inputs(np.zeros(17),dict(scaled=True),900,c,Supports(),0.)
            self.assertAlmostEqual(z[-1],1.-900/c)

