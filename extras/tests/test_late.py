from types import SimpleNamespace
import unittest
import numpy as np
from tools.late import Change,onset,summary,STEPS,ARMS


class LateInformation(unittest.TestCase):
    def test_sensor_and_one_shot(self):
        e=SimpleNamespace(x=0.,next=0,t=0,skip=4)
        switch=Change(360,40)
        q=np.zeros((1,9))
        self.assertIsNone(switch(e,3.6,q,q,[]))
        self.assertEqual(switch(e,3.58,q,q,[]),40)
        self.assertEqual(switch.at,0)
        self.assertIsNone(switch(e,3.,q,q,[]))
        self.assertEqual(switch.actual,3.58)

    def test_readout_is_spatial(self):
        e=SimpleNamespace(x=2.,next=0,t=1,skip=5)
        q=np.zeros((6,9))
        late=Change(60,12)
        self.assertIsNone(late(e,2.8,q,q,[0]))
        self.assertEqual(late(e,2.5,q,q,[0]),12)
        self.assertEqual(late.at,1)
        e.next=1
        self.assertIsNone(Change(60,12)(e,2.,q,q,[0]))

    def test_divergence_stops_at_prior_contact(self):
        a=np.zeros((8,6))
        b=a.copy()
        b[3,5]=1.
        self.assertEqual(onset(a,b,(15,20),4),-1)
        self.assertEqual(onset(b,a,(16,-1),4),3)
        self.assertEqual(onset(a,b,(-1,0),4),-1)

    def test_control_is_specific_to_initial_reading(self):
        rows=[]
        for task in ("cat","walk"):
            for a,b in ARMS:
                initial=int(a==40)
                for cm in (*STEPS,-1):
                    for k in (7,8,81001):
                        jump=int(k==7) if cm>=0 else initial
                        rows.append(dict(task=task,source="A",key=k,initial=a,threshold_cm=cm,
                           base_jump=initial,jump=jump,delta=jump-initial,changed=int(cm>=0),
                           before_hit=int(cm>=0),changes_motor=int(cm>=0),hit=1-jump))
        stats=summary(rows,(7,8))
        for row in stats:
            self.assertEqual(row["n"],2)
            if row["threshold_cm"]==-1:
                self.assertEqual(row["difference"],0.)
            else:
                self.assertEqual(row["difference"],.5 if row["initial"]==12 else -.5)
                self.assertAlmostEqual(row["se"],.5)

