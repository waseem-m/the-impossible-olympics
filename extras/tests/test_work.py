import unittest
import numpy as np
from measure import spec
from running import Run
from tools.work import model,work

from tests.evidence import recorded


class TestWork(unittest.TestCase):
    def test_reversal_mid_command(self):
        # One 120 Nm actuator turns 0.30 rad in each direction during
        # one command. The displacement over the whole command is zero.
        m=model("cat")
        u=np.zeros((1,6))
        u[0,0]=1.
        q=np.tile(m.qpos0,(6,1))
        i=m.jnt_qposadr[m.actuator_trnid[0,0]]
        q[:,i]+=[0,.1,-.1,.05,-.05,0]
        trace=[]
        row=work(m,q,u,5,0,5,path=trace)
        np.testing.assert_allclose(trace,[0,12,12,30,30,36],atol=1.e-12)
        self.assertAlmostEqual(row["positive"],36.)
        self.assertAlmostEqual(row["absorbed"],36.)
        self.assertAlmostEqual(row["net"],0.)
        self.assertAlmostEqual(row["coarser"],0.)

    def test_left_power_is_negative(self):
        m=model("walk")
        q=np.tile(m.qpos0,(9,1))
        q[:,m.jnt_qposadr[m.actuator_trnid[4,0]]]+=np.arange(9)*.025
        u=np.zeros((2,6))
        u[:,4]=[1.,-.5]
        row=work(m,q,u,4,4,8)
        self.assertAlmostEqual(row["positive"],0.)
        self.assertAlmostEqual(row["absorbed"],5.)
        self.assertAlmostEqual(row["net"],-5.)
        self.assertEqual(work(m,q,u,4,0,0)["commands"],0)
        u[1,4]=-1.2
        with self.assertRaises(AssertionError):
            work(m,q,u,4,4,8)

    @recorded
    def test_geometry_and_observations_on_every_approach(self):
        for task,source in (("cat","flying/gauge/384"),("walk","flight/focus/512")):
            for cue,cm in (("low",12),("fixed",26),("tall",40)):
                p,cfg=spec(task,source)
                q,override=spec(task,cue+"-gauge/"+source)
                self.assertEqual(p,q)
                e,control=Run(cfg),Run(override)
                args=dict(key=91001,height="varied",layout=(15,28,36,42,10,20,39))
                a,_=e.reset(options=args)
                b,_=control.reset(options=args)
                np.testing.assert_array_equal(a,b)
                np.testing.assert_array_equal(e.model.geom_size,control.model.geom_size)
                self.assertEqual(e.bars,control.bars)
                for i,(x,_) in enumerate(e.bars):
                    for env in (e,control):
                        env.next=i
                        env.data.qpos[0]=env.x0+x-1.75
                    e.test_gate=i
                    e.cue=cm/100
                    np.testing.assert_array_equal(e.obs(),control.obs())
                    e.cue=None
                    self.assertFalse(np.array_equal(e.obs(),control.obs()))
                if cm!=26:
                    with self.assertRaises(ValueError):
                        control.reset(seed=31095)
                e.close()
                control.close()


if __name__=="__main__":
    unittest.main()

