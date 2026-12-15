"""The fixed right leg is part of the transition. Only the left action is sampled."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from gymnasium import spaces
from leg_policy import ROOT, VIEWS, load_pair
from pilots import Trial

OUT = ROOT.parent / "partner"
SOURCE = ROOT / "training/256.pt"
FULL = ROOT / "training/full-256.pt"


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


class Partner(Trial):
    def __init__(self):
        super().__init__("walker2d", survival=3.)
        self.limit = 2500
        self.action_space = spaces.Box(-1., 1., (3,), dtype=np.float32)
        self.right = load_pair(SOURCE)

    def step(self, left):
        # Both receive the same state before the first physics substep.
        assert left.shape == (3,)
        command = self.right(self.obs())
        command[3:] = left
        return super().step(command)


@torch.no_grad()
def initialize(p, factor):
    source = torch.load(FULL, map_location="cpu", weights_only=True)
    leg = torch.load(SOURCE, map_location="cpu", weights_only=True)
    for k, v in leg.items():
        assert torch.equal(v, source["action_net.leg."+k])
    target = p.state_dict()
    for k, v in target.items():
        if k == "log_std":
            v.copy_(source[k]+np.log(factor))
        elif k.startswith("mlp_extractor.policy_net."):
            part = k.split("policy_net.")[1]
            if part == "0.weight":
                v.zero_()
                v[:,list(VIEWS[1])] = leg[part]
            else:
                v.copy_(leg[part])
        elif k.startswith("action_net."):
            v.copy_(leg["4."+k.split(".")[-1]])
        else:
            v.copy_(source[k])
    p.load_state_dict(target)


@lru_cache(None)
def paired(path):
    from actors import actor
    right = load_pair(SOURCE)
    left = actor(path)

    def predict(ob):
        command = right(ob)
        command[3:] = left(ob)
        return command
    return predict
