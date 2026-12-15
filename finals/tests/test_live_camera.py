import unittest
import numpy as np
from track import race_camera, fall_position

class Camera(unittest.TestCase):
    def test_fallen_lane_display(self):
        pose = np.array([[[350., 562.], [430., 559.]]])
        assert fall_position(pose) is None
        assert fall_position(pose - [12, 0]) == "Fall to the left"
        assert fall_position(pose + [1500, 0]) == "Fall to the right"
        assert fall_position(pose) is None

    def test_positions(self):
        cam,scale=None,None
        for k in range(601):
            hi=k*.04
            cam,scale=race_camera(hi*.3,hi,80.,.01,cam,scale)
            assert 1920./scale==40.
            assert abs(1100-cam*scale-384.)<1e-8
        ahead,_=race_camera(16.,24.6,80.,.01,cam,scale)
        assert 0<ahead-cam<.005

    def test_field(self):
        cam,scale=None,None
        for tick in range(5001):
            hi=tick*.2
            lo=-tick*.004
            cam,scale=race_camera(lo,hi,85.,.02,cam,scale)
            assert 1100+(lo-cam-1.1)*scale>=325.99
            assert 1100+(hi-cam+1.2)*scale<=1810.01
            assert 0<scale<=48
        assert scale<2
