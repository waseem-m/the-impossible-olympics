"""Small SDL2 desktop display. No HTTP server, browser, OpenGL or CUDA required."""

import ctypes as C
from ctypes.util import find_library
import sys
import cv2 as cv
import numpy as np

P, I, U, B = C.c_void_p, C.c_int, C.c_uint32, C.c_char_p


class Screen:
    def __init__(self, fullscreen=False, size=(1440, 810)):
        self.dll = C.CDLL(find_library("SDL2-2.0") or "libSDL2-2.0.so.0")

        def api(name, result, *args):
            func = getattr(self.dll, "SDL_" + name)
            func.restype, func.argtypes = result, list(args)
            return func

        self.error = api("GetError", B)
        self.stop = api("Quit", None)
        self.check(api("Init", I, U)(0x20))
        self.driver = api("GetCurrentVideoDriver", B)().decode()
        self.window_flags = api("GetWindowFlags", U, P)
        self.fullscreen = False
        api("SetHint", I, B, B)(b"SDL_RENDER_SCALE_QUALITY", b"1")
        api("SetHint", I, B, B)(b"SDL_VIDEO_MINIMIZE_ON_FOCUS_LOSS", b"0")
        rect = (I * 4)()
        if api("GetDisplayUsableBounds", I, I, P)(0, C.byref(rect)) == 0:
            w = min(size[0], rect[2] - 24, int((rect[3] - 64) * 16 / 9))
            size = (max(w, 640), max(360, round(w * 9 / 16)))
        self.win = api("CreateWindow", P, B, I, I, I, I, U)(
            b"The Impossible Olympics  /  Live", 0x2FFF0000, 0x2FFF0000, *size, 0x24
        )
        self.require(self.win)
        self.renderer = api("CreateRenderer", P, P, I, U)(self.win, -1, 0)
        self.require(self.renderer)
        self.check(api("RenderSetLogicalSize", I, P, I, I)(self.renderer, 1920, 1080))
        if sys.byteorder != "little":
            raise RuntimeError("This SDL build requires a little-endian machine")
        self.texture = api("CreateTexture", P, P, U, I, I, I)(
            self.renderer, 0x16362004, 1, 1920, 1080
        )  # ARGB8888
        self.require(self.texture)
        self.blit = api("UpdateTexture", I, P, P, P, I)
        self.clear = api("RenderClear", I, P)
        self.copy = api("RenderCopy", I, P, P, P, P)
        self.present = api("RenderPresent", None, P)
        self.poll = api("PollEvent", I, P)
        self.event = (U * 16)()
        self.set_fs = api("SetWindowFullscreen", I, P, U)
        self.destroy = api("DestroyWindow", None, P)
        self.drop_renderer = api("DestroyRenderer", None, P)
        self.drop_texture = api("DestroyTexture", None, P)
        self.pixels = np.empty((1080, 1920, 4), np.uint8)
        if fullscreen:
            self.toggle()

    def require(self, ok):
        if not ok:
            raise RuntimeError(self.error().decode(errors="replace"))

    def check(self, result):
        self.require(result == 0)

    def toggle(self):
        self.check(self.set_fs(self.win, 0 if self.fullscreen else 0x1001))
        self.fullscreen = bool(self.window_flags(self.win) & 1)

    def show(self, image):
        cv.cvtColor(image, cv.COLOR_BGR2BGRA, dst=self.pixels)
        self.check(self.blit(self.texture, None, self.pixels.ctypes.data, self.pixels.strides[0]))
        self.check(self.clear(self.renderer))
        self.check(self.copy(self.renderer, self.texture, None, None))
        self.present(self.renderer)

    def events(self):
        a = self.event
        while self.poll(C.byref(a)):
            if a[0] == 0x100:
                yield ("quit",)
            elif a[0] == 0x300 and not (a[3] & 0xFF00):  # ignore keyboard repeats
                key = a[5]
                name = {
                    13: "space",
                    32: "space",
                    27: "escape",
                    1073741904: "left",
                    1073741903: "right",
                    1073741906: "up",
                    1073741905: "down",
                    1073741892: "f",
                    1073741912: "space",
                    8: "backspace",
                }.get(key)
                if name or key < 128:
                    yield ("key", name or chr(key).lower())
            elif a[0] == 0x401 and a[4] & 255 == 1:
                yield ("click", int(a[5]), int(a[6]))
            elif a[0] == 0x400:
                yield ("move", int(a[5]), int(a[6]))
            elif a[0] == 0x200 and a[3] & 255 == 13:
                yield ("blur",)

    def close(self):
        self.drop_texture(self.texture)
        self.drop_renderer(self.renderer)
        self.destroy(self.win)
        self.stop()
