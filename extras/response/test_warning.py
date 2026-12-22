import unittest
import numpy as np
from response import engine as e,pilot as p


class Timing(unittest.TestCase):
    def test_signal_only(self):
        requests = []
        obs = np.arange(83,dtype=np.float32)
        obs[-8:] = 0.
        responder = e.Response(lambda x:x,lambda x:requests.append(x) or 50)
        np.testing.assert_array_equal(obs,responder(obs))
        fire = obs.copy()
        fire[-5] = 1.
        for k in range(250):
            fire[-1] = k/250
            got = responder(fire)
            np.testing.assert_array_equal(got,obs if k<50 else fire)
        self.assertEqual(len(requests),1)
        np.testing.assert_array_equal(requests[0],obs[:18])
        restore = obs.copy()
        restore[-8] = 1.
        np.testing.assert_array_equal(responder(restore),restore)
        self.assertEqual(responder.masked,50)
        self.assertRaises(ValueError,e.Response(lambda x:x,lambda _:5),np.r_[obs[:-5],1.,0.,0.,0.,0.])

    def test_matching(self):
        schedule = [{"key":i,"slot":i%15} for i in range(48)]
        js = p.jobs(schedule,p.PERMUTE)
        self.assertEqual([k for _,k,_ in js],list(range(48))*2)
        self.assertEqual(sorted(j for _,_,j in js[:48]),sorted(j for _,_,j in js[48:]))
        self.assertNotEqual([j for _,_,j in js[:48]],[j for _,_,j in js[48:]])
        self.assertEqual(len(p.plans()),48)

    def test_uninterrupted(self):
        example,seed,key = "reached",7101,378801
        record,_ = e.assignment((example,seed,key))
        before = None
        for lag in (0,100,250):
            act = lambda _:lag
            row,obs,poses = e.match(key,None,act,True,e.rival(example,seed))
            same,x,_ = e.match(key,record["slot"],act)
            self.assertEqual(same,row)
            np.testing.assert_array_equal(x,obs)
            self.assertEqual(len(poses),4*row["stop"]+1)
            if before is None:
                before = row["before"]
                for field in ("trace","metres","recovery"):
                    self.assertEqual(row[field],record[field])
            self.assertEqual(row["before"],before)
            self.assertEqual(row["slot"],record["slot"])


if __name__=="__main__":
    unittest.main()
