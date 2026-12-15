import unittest
import numpy as np
from steps import Supports, Stride
from walk import Walk, REF, actor, trial


class TestSupports(unittest.TestCase):
    def test_rejections(self):
        s=Supports()
        def attempt(side,x,n=4,fall=False,two=False):
            return sum(s.update(.2*side,.3 if two or side==1 else 0,.3 if two or side==-1 else 0,x,fall)
                       for _ in range(n))
        assert attempt(1,.15)==0 and s.last==1
        assert attempt(1,.6)==0
        assert attempt(-1,.2)==0 and s.last==1
        assert attempt(-1,.6,two=True)==0
        assert attempt(-1,.6,n=3)==0
        assert attempt(-1,.6,n=1)==1 and s.last==-1
        assert attempt(-1,.9)==0
        assert attempt(1,.98,fall=True)==0 and s.count==1

    def test_physics(self):
        a=Walk(scaled=True)
        b=Stride({"bonus":24,"mult":.1,"scaled":True})
        x,_=a.reset(seed=114)
        y,_=b.reset(seed=114)
        np.testing.assert_array_equal(x,y[:18])
        ref=actor(REF/"alternating.pt")
        c=Walk()
        o,_=c.reset(seed=114)
        count=0
        for _ in range(2500):
            u=ref(o)
            o,*_=c.step(u)
            x,r,done,_,_=a.step(u)
            y,rr,done2,_,m=b.step(u)
            assert done==done2
            np.testing.assert_array_equal(x,y[:18])
            np.testing.assert_array_equal(a.data.qpos,b.data.qpos)
            assert abs(rr-.1*(r+24*m["accepted"]))<1e-7
            count+=m["accepted"]
            if done:
                break
        assert count>0
        a.close()
        b.close()
        c.close()
