"""Read back a software display. Require the in-memory SDL driver for this test."""

import ctypes as C
import os
import unittest

import numpy as np
from display import I, P, U
from arena_runtime.projection import Screen, BaseScreen


@unittest.skipUnless(os.environ.get("SDL_VIDEODRIVER") == "dummy", "Set SDL_VIDEODRIVER=dummy")
class Projection(unittest.TestCase):
    def test_full_frame_reaches_the_display(self):
        display = Screen()
        self.addCleanup(display.close)
        self.assertEqual(display.driver, "dummy")
        # Capture just before presenting. Reuse the same renderer and the SDL
        # logical viewport to test the full-resolution source and letterbox.
        get_size = display.dll.SDL_GetRendererOutputSize
        get_size.restype = I
        get_size.argtypes = [P, C.POINTER(I), C.POINTER(I)]
        read = display.dll.SDL_RenderReadPixels
        read.argtypes = [P, P, U, P, I]
        read.restype = I
        present = display.present
        snapshots = []

        def capture(renderer):
            w, h = I(), I()
            display.check(get_size(renderer, C.byref(w), C.byref(h)))
            view = np.zeros((h.value, w.value, 4), np.uint8)
            display.check(read(renderer, None, 0x16362004, view.ctypes.data, view.strides[0]))
            snapshots.append(view)
            present(renderer)

        display.present = capture
        with self.assertRaises(ValueError):
            display.show(np.zeros((720, 1280, 3), np.uint8))
        rng = np.random.default_rng(2026)
        for i in range(3):
            if i:
                display.toggle()
            frame = rng.integers(0, 256, (1080, 1920, 3), dtype=np.uint8)
            BaseScreen.show(display, frame)
            display.show(frame)
            self.assertGreater(snapshots[-1][:, :, :3].std(), 1.0)
            np.testing.assert_array_equal(snapshots[-1], snapshots[-2])
