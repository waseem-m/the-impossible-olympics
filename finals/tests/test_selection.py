import unittest
import numpy as np
from walker_select import SECOND, VALID, SHORT, TEST, key
from walk import summarize
from lineup import LeadCounter

class TestSelection(unittest.TestCase):
    def test_separation(self):
        assert len(set((*VALID,*SHORT,*TEST,*SECOND)))==235
        assert len(TEST)==len(SECOND)==100
    def test_finish_order(self):
        r=dict(name="a",round=23,goal=.9,finish=.9,metres=73,median_sustained=9,median_balance=.4)
        assert key(dict(r,goal=.91,metres=60))<key(r)<key(dict(r,goal=.89,metres=100))
    def test_late_window(self):
        x=np.zeros((2500,3))
        x[1874]=[.1,.15,.05]
        x[1875]=[-.1,.05,.15]
        x[1876]=[.1,.15,.10]
        assert summarize(x)["changes"]==1 and summarize(x)["late"]==0
        x[-1]=[.1,.15,.05]
        assert summarize(x)["changes"]==2 and summarize(x)["late"]==1
    def test_live_counter(self):
        rows=np.random.default_rng(9).normal(size=(2500,3))
        rows[:,1:]=abs(.2*rows[:,1:])
        counter=LeadCounter()
        for row in rows:
            counter.update(*row)
        assert counter.changes==summarize(rows)["changes"]
