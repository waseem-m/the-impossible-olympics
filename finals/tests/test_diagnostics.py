import unittest
import numpy as np
from diagnostics import standard_run, benchmark_vector
from arena import Race, script
from gymnasium.envs.mujoco.half_cheetah_v5 import HalfCheetahEnv

class Transfer(unittest.TestCase):
    def test_input_conversion(self):
        a=HalfCheetahEnv()
        b=Race()
        o,_=a.reset(seed=4311)
        x,_=b.reset(seed=4311,options=dict(tape=script()))
        np.testing.assert_array_equal(benchmark_vector(o,0),x)
        assert benchmark_vector(o,999)[-1]==np.float32(.001)
        a.close()
        b.close()
    def test_raw_return(self):
        r=standard_run(lambda _:np.ones(6,np.float32)*.5,4311)
        assert np.isclose(r["control_cost"],150.)
