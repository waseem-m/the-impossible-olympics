"""One full-resolution software blit. Reuse the established SDL2 input mapping."""

import ctypes as C
import cv2 as cv
import numpy as np

from display import Screen as BaseScreen, P, I


class Screen(BaseScreen):
    """Write the entire native streaming texture directly, then present on the UI thread."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.lock = self.dll.SDL_LockTexture
        self.lock.argtypes = [P, P, C.POINTER(P), C.POINTER(I)]
        self.lock.restype = I
        self.unlock = self.dll.SDL_UnlockTexture
        self.unlock.argtypes = [P]
        self.unlock.restype = None

    def show(self, image):
        if image.shape != self.pixels.shape[:2] + (3,) or image.dtype != np.uint8:
            raise ValueError("Expected a 1920 by 1080 BGR frame")
        address, pitch = P(), I()
        self.check(self.lock(self.texture, None, C.byref(address), C.byref(pitch)))
        try:
            h, w = image.shape[:2]
            if pitch.value < 4 * w or not address.value:
                raise RuntimeError("Invalid SDL2 streaming texture")
            # SDL2/SDL_LockTexture supplies a write-only region. The pitch can
            # include padding at the right. No view is retained past unlock.
            n = pitch.value * (h - 1) + 4 * w
            buf = (C.c_ubyte * n).from_address(address.value)
            pixels = np.ndarray((h, w, 4), np.uint8, buffer=buf, strides=(pitch.value, 4, 1))
            cv.cvtColor(image, cv.COLOR_BGR2BGRA, dst=pixels)
        finally:
            self.unlock(self.texture)
        self.check(self.clear(self.renderer))
        self.check(self.copy(self.renderer, self.texture, None, None))
        self.present(self.renderer)
