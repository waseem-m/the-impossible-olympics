"""A fixed opening, then a single dolly speed. No within-stride tracking."""

import numpy as np


def dolly(x):
    leader = x.max(0)
    idx = np.flatnonzero(leader >= 24.5)
    ramp = 1.2
    path = np.full(x.shape[1], 13.0)
    if idx.size:
        j = idx[0]
        u = np.maximum(np.arange(x.shape[1]) - j, 0) / 100
        v = 0.85 * (leader[-1] - leader[j]) / max(u[-1] - 0.5 * ramp, 1.0)
        # Integrated cosine speed ramp.
        r = np.minimum(u, ramp)
        path += max(0, v) * (
            0.5 * r - 0.5 * ramp / np.pi * np.sin(np.pi * r / ramp) + np.maximum(u - ramp, 0)
        )
    width = np.maximum.reduce(
        [np.full_like(path, 40), (leader - path) / 0.427, (path - x.min(0)) / 0.35]
    )
    if idx.size:
        # One planned zoom, independent of individual impacts and gait cycles.
        ease = 0.5 - 0.5 * np.cos(np.pi * np.minimum(1, u / max(0.1, u[-1])))
        width = 40 + ease * max(0, np.max((width - 40) / np.maximum(ease, 0.001)))
    return path, 1920 / width
