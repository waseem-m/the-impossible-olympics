import unittest
import numpy as np
from geometry import axes,distance
from tools.between import chain,divide,bound,sweep


class Interpolation(unittest.TestCase):
    def test_collision_hidden_between_samples(self):
        def actual(t):
            return np.array([abs(t-.375)-.012])
        d=np.vstack([actual(t) for t in (0.,1.)])
        result=divide(d,np.ones((1,1)),actual)
        self.assertTrue(d.min()>0)
        self.assertEqual(result["interpolation"],"overlap")
        self.assertEqual(result["closest_tick"],.375)
        self.assertLess(result["sampled_mm"],-11.9)

    def test_close_pass_requires_midpoint(self):
        # A conservative bound may be loose. Do not call unresolved a hit.
        actual=lambda t:np.array([abs(t-.375)+.012])
        d=np.vstack([actual(t) for t in (0.,1.)])
        speeds=np.array([[1.3]])
        r=divide(d,speeds,actual,max_depth=1)
        self.assertEqual(r["interpolation"],"unresolved")
        r=divide(d,speeds,actual)
        self.assertEqual(r["interpolation"],"separated")
        self.assertGreater(r["lower_mm"],0.)
        self.assertLessEqual(r["lower_mm"],12.+1e-5)

    def test_two_links_and_exact_touch(self):
        actual=lambda t:np.array([1.,abs(t-1.25)])
        d=np.vstack([actual(t) for t in (0.,1.,2.)])
        result=divide(d,np.ones((2,2)),actual)
        self.assertEqual(result["interpolation"],"unresolved")
        self.assertEqual(result["sampled_mm"],0.)
        with self.assertRaises(AssertionError):
            bound(d[:-1],d[1:],np.zeros((2,2)))

    def test_hinge_bound_on_random_pose_changes(self):
        rng=np.random.default_rng(73102)
        for task in ("cat","walk"):
            rig=chain(task)
            q=rng.normal(size=(90,9))
            q[0,0]=.412
            q[:,1]+=1.2
            p,r,_,_=axes(task,q)
            caps=rig.limits(np.diff(q,axis=0))
            observed=np.linalg.norm(np.diff(p,axis=0),axis=-1)
            self.assertTrue(np.all(observed<=caps[:,:,None]+1e-12))
            for i in range(8):
                np.testing.assert_allclose(rig.pose(q[i],q[0,0]),p[i],atol=1e-13)
            d=distance(p,r,50.,.4)
            self.assertEqual(sweep(task,q,50.,.4,d)["interpolation"],"separated")

    def test_geometric_intersection_on_pure_slide(self):
        for task in ("cat","walk"):
            rig=chain(task)
            q=np.array([rig.model.qpos0,rig.model.qpos0])
            q[:,0]=(0.,5.)
            p,r,_,_=axes(task,q)
            floor=(p[0,:,:,1].min(axis=1)-r).min()
            q[:,1]+=.01-floor
            p,r,_,_=axes(task,q)
            d=distance(p,r,2.5,.4)
            self.assertTrue(d.min()>0.)
            self.assertEqual(sweep(task,q,2.5,.4,d)["interpolation"],"overlap")

