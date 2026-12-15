"""Real wall-clock display check using SDL's dummy video driver. No actual monitor is tested."""

import ctypes as C
import argparse
import os
import time
import json
import numpy as np
from live import Screen, handle, draw, setup_screen, Show
from meet import LIVE_LENGTHS


def push(display, *values):
    raw = (C.c_uint32 * 16)(*values)
    method = display.dll.SDL_PushEvent
    method.argtypes = [C.c_void_p]
    method.restype = C.c_int
    assert method(C.byref(raw)) == 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=int, choices=LIVE_LENGTHS, default=20)
    seconds = parser.parse_args().duration
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    threads = setup_screen()
    screen = Screen()
    s = Show("Shuffle", 81001, logs=None, seconds=seconds)
    try:
        handle(screen, s)
        screen.show(draw(s))
        push(screen, 0x300, 0, 0, 1, 0, ord("h"))
        handle(screen, s)
        assert s.help
        push(screen, 0x300, 0, 0, 1, 0, ord("h"))
        handle(screen, s)
        assert not s.help
        screen.show(draw(s))
        # Left click on the Relay tab in the 1920 x 1080 presentation coordinates.
        push(screen, 0x401, 0, 0, 0, 0x0101, 715, 124)
        handle(screen, s)
        assert s.mode == "Relay", s.mode
        screen.show(draw(s))
        push(screen, 0x300, 0, 0, 1, 0, 32)
        handle(screen, s)
        assert s.phase == "count"
        s.advance(3.0)
        assert s.phase == "live"
        started = time.perf_counter()
        previous = started
        frames = []
        next_call = iter([(seconds * t, key) for t, key in
                          ((.1,"1"),(.25,"2"),(.5,"3"),(.7,"0"),(.95,"1"),(.98,"0"),(2,None))])
        stop, key = next(next_call)
        while s.phase != "end":
            now = time.perf_counter()
            if now - started > seconds + 30:
                raise RuntimeError("Real time test overran by 30 s")
            s.advance(now - previous)
            previous = now
            if s.heat.seconds >= stop:
                push(screen, 0x300, 0, 0, 1, 0, ord(key))
                stop, key = next(next_call)
            handle(screen, s)
            screen.show(draw(s))
            work = time.perf_counter() - now
            frames.append(work * 1e3)
            time.sleep(max(0.0, 1 / 60 - work))
        elapsed = time.perf_counter() - started
        result = s.heat.result()
        assert len(result["inputs"]) == 6 and len(result["tape"]) == seconds * 20
        assert result["tape"][s.heat.plan.relay[0][0]][2:] == [0, 2, 1]
        print(
            json.dumps(
                dict(
                    driver="SDL2 dummy",
                    drawing_threads=threads,
                    width=1920,
                    height=1080,
                    heat="Relay + 3 simultaneous control simulations",
                    frames=len(frames),
                    simulated_s=seconds,
                    wall_s=elapsed,
                    mean_fps=len(frames) / elapsed,
                    median_work_ms=np.median(frames),
                    p95_work_ms=np.percentile(frames, 95),
                    input_actions=result["inputs"],
                    matched_decisions=len(result["tape"]),
                ),
                indent=2,
            )
        )
    finally:
        s.close()
        screen.close()


if __name__ == "__main__":
    main()
