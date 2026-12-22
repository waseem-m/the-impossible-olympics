import unittest
import numpy as np

from choices import cut


class Threshold(unittest.TestCase):
    def test_thresholds(self):
        p = np.zeros((2,3,20))
        p[:,:,2] = [.5,.51,.7]
        p[:,0,7] = .8
        p[1,:,:] = .1
        active = np.ones((3,20),bool)
        active[2,2:] = False
        np.testing.assert_array_equal(cut.choose(p,active,.5),[[7,2,20],[20,20,20]])
        np.testing.assert_array_equal(cut.choose(p,active,.05),[[2,2,20],[0,0,0]])
        np.testing.assert_array_equal(cut.choose(p,active,.8),np.full((2,3),20))
        self.assertEqual(cut.GRID[0],.5)
        self.assertEqual(len(set(cut.GRID)),11)

    def test_same_distance_on_early_exit(self):
        a = cut.c.Races(np.arange(2),np.array([np.full(21,3.),np.arange(21.)]),None,None)
        np.testing.assert_array_equal(cut.distance(np.array([[3,0],[20,5]]),a),[[3,0],[3,5]])
