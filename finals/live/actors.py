"""Inference with the exact, unbatched CPU operations used by the stadium capture."""

from functools import lru_cache
from pathlib import Path
import numpy as np
import torch

BASE = Path(__file__).resolve().parent
torch.set_num_threads(1)
NAMES = ("Blitz", "Atlas", "Jolt")
FILES = ("earth101", "Atlas", "Jolt")


@lru_cache(maxsize=24)
def actor(path):
    weights = torch.load(path, weights_only=True, map_location="cpu")
    layers = [
        (weights[k + ".weight"], weights[k + ".bias"])
        for k in ("mlp_extractor.policy_net.0", "mlp_extractor.policy_net.2", "action_net")
    ]
    if not all(torch.isfinite(v).all() for row in layers for v in row):
        raise ValueError("Non-finite policy weights")

    def predict(obs):
        value = torch.from_numpy(np.asarray(obs, dtype=np.float32))[None]
        for i, (W, b) in enumerate(layers):
            value = torch.nn.functional.linear(value, W, b)
            if i < 2:
                value = value.tanh()
        return value[0].clamp(-1, 1).numpy()

    return predict


def runner(i):
    return actor(BASE / "runners" / (FILES[i] + ".pt"))
