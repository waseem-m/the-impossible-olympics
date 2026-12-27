"""Parity must follow the lane's reset even when a wrong course would also finish."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from tier1.common import save
from unittest.mock import patch
import numpy as np
from . import spring


class SpringTests(unittest.TestCase):
    def test_transfer_receipts_and_recovery(self):
        from .report import quarantine, transfer_rows
        from .data import receipt
        with TemporaryDirectory() as tmp:
            out=Path(tmp)
            target=out/'spring/parity.json'
            save(out/'errors/attempt/3.json',dict(target=str(target)))
            self.assertIn('1 unresolved',quarantine(out))
            save(target,dict(commands=3395))
            self.assertIn('0 unresolved',quarantine(out))
            row=dict(finish=True,distance=24,metres=24,time=6,offsets=[0])
            for k in range(24):
                save(receipt(out,f'gap0-{k}',1,'runner'),dict(rows=[row]))
            result,=transfer_rows(out,['runner'])
            self.assertEqual((result['modules'],result['n'],result['finishes']),(1,24,24))

    def test_lane_episode_and_reference(self):
        def reference(r,act,key,template,line,cap,retain_trace):
            self.assertTrue(retain_trace)
            self.assertEqual((line,cap),(100,80))
            self.assertEqual(template,spring.lengths.running(key,self.tier,True,None,None,2))
            return dict(commands=1,qpos=[self.pose])

        def step(env,u):
            env.actions.append(u)
            self.pose=env.data.qpos.copy()
            return None,0,True,False,{}

        job=dict(seed=209101,history=True,parent={})
        raw=np.zeros(413,dtype=np.float32)
        with patch.object(spring,'reader',return_value=(lambda:raw,None)), \
             patch.object(spring.sim,'load',return_value=lambda x:np.zeros(6)), \
             patch.object(spring.Adapt,'step',step):
            for lane,tier in [(5,'ordinary'),(4,'hard')]:
                self.tier=tier
                self.pose=None
                # Use actual reset coordinates in the independent reference fixture.
                def replay(*args,**kw):
                    env=spring.Adapt(job,lane)
                    env.reset()
                    self.pose=env.data.qpos.copy()
                    env.close()
                    return reference(*args,**kw)
                with patch.object(spring.sim,'run',side_effect=replay):
                    result=spring.verify_race(job,lane)
                    self.assertEqual(result['tier'],tier)
                    self.assertEqual(result['key'],2011000000+lane*100000)
            with patch.object(spring.sim,'run',return_value=dict(commands=1,qpos=[np.zeros(9)])):
                with self.assertRaises(AssertionError):
                    spring.verify_race(job)


if __name__=='__main__':
    unittest.main()
