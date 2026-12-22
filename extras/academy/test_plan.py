import unittest
from collections import Counter
import numpy as np
from academy.timetable import ARMS,PREP,GRAD,schedule,ends,snapshots
from academy.train import Practice, SPAN
from academy.environment import Lesson


class Clock(unittest.TestCase):
    def test_distribution(self):
        for seed in (650,884):
            orders = {n:schedule(n,256,seed) for n in ARMS}
            for n,order in orders.items():
                self.assertEqual(len(order),256)
                self.assertEqual(order[-8:],["race"]*8)
                self.assertEqual(order.count("race"),256 if n=="direct" else 128)
                self.assertEqual(order,schedule(n,256,seed))
            for n in ("mix","run-first","revisit"):
                self.assertEqual(Counter(orders[n]), Counter(orders["academy"]))
            self.assertEqual(["stride" if s=="up" else s for s in orders["academy"]],orders["no-up"])
            self.assertEqual(orders["ramp"][:128],["low"]*64+["medium"]*64)
            self.assertEqual(orders["academy"][128:],orders["ramp"][128:])
            self.assertNotEqual(orders["revisit"],orders["academy"])
            for n,stages in [("academy",PREP),("revisit",GRAD)]:
                for task,t in ends(stages).items():
                    self.assertIn(t,snapshots(n))
                    self.assertEqual(orders[n][t*2-1],task)
                    self.assertNotEqual(orders[n][t*2],task)

    def test_same_task_start_stream(self):
        a = Practice(["run","stand","run"],313,1,2)
        b = Practice(["run","run","run"],313,1,2)
        a.reset()
        b.reset()
        self.assertEqual(a.key,b.key)
        a.counter = SPAN
        a.reset()
        a.counter = 2*SPAN
        np.testing.assert_array_equal(a.reset()[0],b.reset()[0])
        self.assertEqual(a.key,b.key)

    def test_version_physics(self):
        a,b = Lesson(version=1),Lesson(version=2)
        for task in ("up","run","stride","race"):
            a.begin(task,1989)
            b.begin(task,1989)
            while not a.stop:
                u = np.zeros(6)
                x,y = a.step(u),b.step(u)
                np.testing.assert_array_equal(x[0],y[0])
                self.assertEqual(x[2:],y[2:])

    def test_endure(self):
        e = Lesson()
        e.begin("endure",1043)
        self.assertEqual(e.limit*e.dt,20)
        self.assertFalse(e.bars)
        self.assertFalse(e.static)
