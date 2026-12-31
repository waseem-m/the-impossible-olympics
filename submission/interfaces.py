"""Table 1. Check the actual observation and motor interfaces on a demo reset."""

import numpy as np
from actors import actor
from evidence_io import require
from tier1 import portable
from tier1.lane import Lane
from tier1.obstacles import ENTRANT, Track, card, ordinary, source_actor

KEY = 81001  # Original exhibition number, within the native Cat reset range.


def inspect_policy(label, obs, weights, width):
    require(obs.shape == (width,) and np.isfinite(obs).all(), f"Invalid {label} input")
    action = actor(weights)(obs)
    require(action.shape == (6,) and np.isfinite(action).all(), f"Invalid {label} action")
    print(f"Table 1 | {label} | {width} inputs → {action.size} motors")


def check():
    for body, specialist in ENTRANT.items():
        seed = portable.available("running", body)[0]
        lane = Lane(body)
        try:
            obs, _ = lane.reset(options={"key": KEY, "tape": np.zeros(lane.n, dtype=np.int8)})
            inspect_policy(f"{body} running", obs, portable.load("running", body, seed, "T1").path, 21)
        finally:
            lane.close()
        track = Track(body, card(specialist)["cfg"])
        try:
            obs = track.begin(KEY, ordinary(body, KEY))
            inspect_policy(specialist, obs, source_actor(specialist), 73 if body == "cat" else 413)
        finally:
            track.e.close()


if __name__ == "__main__":
    check()
