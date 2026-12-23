import itertools
import unittest
import numpy as np

from rival.track import COUNT,REGULAR,TIMES,OUT,SPLIT,simulate
from rival.game import Bank,Timing,assign,point
from rival.evaluate import first_left,reassign,cross_boot


def sample():
    n = 4
    result = np.zeros((n,COUNT,11))
    features = np.zeros((n,COUNT,7),np.float32)
    for i in range(n):
        time = 190 if i==3 else 2500
        features[i,i,6] = 1.
        features[i,:i,5] = 1.
        for j,t in enumerate(TIMES):
            active = int(t<time)
            length = float(np.clip(time-t-250,0,875))
            value = 3.+i*(1+j)**2 if active else 7.
            result[i,j] = (value,time==2500,time,length,3.,7.,10.,4.,active,length>0,length==875)
    mark = np.full((n,COUNT),"a"*64)
    return Bank(np.arange(n),result,features,mark)


class Game(unittest.TestCase):
    def test_force_or_wait(self):
        table = sample()
        env = Timing(table,"clock")
        for i in range(4):
            obs,_ = env.reset(options=dict(index=i))
            self.assertEqual(obs.sum(),1.)
            counter = 0
            while not env.done:
                self.assertTrue((obs[-7:]==0).all())
                obs,r,done,cut,m = env.step(0)
                counter += 1
                self.assertFalse(cut)
                if not done:
                    self.assertEqual(r,0.)
                    self.assertEqual(m,{})
            self.assertEqual(m["time_index"],20)
            self.assertEqual(r,-table.outcomes[i,-1,0]/20)
            self.assertEqual(counter,2 if i==3 else 20)
            with self.assertRaises(ValueError):
                env.step(1)

    def test_live_assignment(self):
        tab = sample()
        choices = assign(tab,"state",lambda data:data[:,-1].astype(int))
        np.testing.assert_array_equal(choices,[0,1,2,20])
        np.testing.assert_array_equal(first_left(tab),choices)
        clock = assign(tab,"clock",lambda data:data[:,-1].astype(int))
        np.testing.assert_array_equal(clock,[20]*4)
        env = Timing(tab,"state")
        env.reset(options=dict(index=1))
        env.step(0)
        _,r,done,_,details = env.step(1)
        self.assertTrue(done)
        self.assertEqual(details,{"time_index":1})
        self.assertEqual(r,-7/20)

    def test_no_outcome_input(self):
        table = sample()
        initial = table.observe(1,0,"state")
        table.outcomes[1,0,0] += 500
        table.sensors[1,1,-1] = 0.
        np.testing.assert_array_equal(table.observe(1,0,"state"),initial)
        obs,_ = Timing(table,"state").reset(options=dict(index=1))
        np.testing.assert_array_equal(obs,initial)

    def test_exact_shuffling(self):
        tab = sample()
        actions = np.array([2,5,0,2])
        exact = np.mean([point(tab,np.array(a)) for a in itertools.permutations(actions)],axis=0)
        np.testing.assert_allclose(reassign(tab,actions),exact)
        self.assertNotAlmostEqual(point(tab,actions)[:,0].mean(),exact[:,0].mean())
        fixed = np.full(4,REGULAR)
        np.testing.assert_allclose(point(tab,fixed),reassign(tab,fixed))

    def test_paired_draws(self):
        z = sample().outcomes[:,:,0]
        a = np.array([[0,2,3,4],[1,2,0,7]])
        out = cross_boot(z,a,2,draws=70,seed=42)
        rng = np.random.default_rng(42)
        w = rng.multinomial(4,np.full(4,.25),size=70)
        v = rng.multinomial(2,np.full(2,.5),size=70)
        for i in range(70):
            starts = np.repeat(np.arange(4),w[i])
            seeds = np.repeat(np.arange(2),v[i])
            dist = z[starts]
            plans = a[seeds][:,starts]
            value = np.mean([dist[np.arange(4),r].mean() for r in plans])
            re = np.mean([dist[:,r].mean() for r in plans])
            np.testing.assert_allclose(out[i],[dist[:,2].mean()-value,re-value],atol=1e-12)

    def test_physics_grid(self):
        self.assertEqual(len(TIMES),21)
        self.assertEqual(TIMES[REGULAR]/125,3.)
        self.assertEqual(TIMES[-1]+250+875+250,2500)
        for left,right in itertools.combinations(SPLIT.values(),2):
            self.assertFalse(set(left)&set(right))

    def test_replay_frozen(self):
        snaps = {}
        for j in (0,REGULAR,20):
            r,z,states,digest,q = simulate("leg",370030,j,True)
            self.assertEqual(r[2]*4+1,len(q))
            self.assertAlmostEqual(r[6]-r[5],r[4])
            for t,point_ in states.items():
                np.testing.assert_array_equal(point_,snaps.setdefault(t,point_))
            file = OUT/"leg-smoke.npz"
            if file.exists():
                v,y,_,h,_ = simulate("leg",370000,j)
                with np.load(file) as f:
                    np.testing.assert_array_equal(f["result"][0,j],v)
                    np.testing.assert_array_equal(f["sensors"][0,j],y)
                    self.assertEqual(f["proof"][0,j],h)


if __name__=="__main__":
    unittest.main()
