"""One 12-input, 3-output controller, applied to each leg at the same instant."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
from stable_baselines3.common.policies import ActorCriticPolicy

ROOT = Path(__file__).resolve().parent / "legs"
# Walker observation: qpos[1:9], clipped qvel, remaining fraction.
# No opposite limb or leg ID. Both legs use the same hinge conventions.
VIEWS = ((0,1,2,3,4,8,9,10,11,12,13,17), (0,1,5,6,7,8,9,10,14,15,16,17))


class Pair(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("views", torch.tensor(VIEWS).flatten(), persistent=False)
        self.leg = nn.Sequential(nn.Linear(12,64), nn.Tanh(), nn.Linear(64,64),
                                 nn.Tanh(), nn.Linear(64,3))

    def forward(self, obs):
        # Two rows per walker, one actor and one set of parameters.
        views = obs.index_select(-1, self.views).reshape(-1,12)
        return self.leg(views).reshape(-1,6)


class LegPolicy(ActorCriticPolicy):
    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        assert self.features_dim == 18 and self.action_space.shape == (6,)
        # Preserve SB3's ordinary full-state critic. Replace the entire actor
        # before optimization, including both hidden layers and the Gaussian scale.
        self.mlp_extractor.policy_net = nn.Identity()
        self.mlp_extractor.latent_dim_pi = 18
        self.action_net = Pair()
        for layer in (self.action_net.leg[0], self.action_net.leg[2]):
            self.init_weights(layer, gain=np.sqrt(2))
        self.init_weights(self.action_net.leg[4], gain=.01)
        self.log_std = nn.Parameter(torch.full((3,), self.log_std_init))
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def _get_action_dist_from_latent(self, latent_pi):
        # Independent noise, tied scales. SB3 sums six log densities before PPO clipping.
        return self.action_dist.proba_distribution(self.action_net(latent_pi), self.log_std.repeat(2))


@lru_cache(maxsize=32)
def load_pair(path):
    model = Pair()
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.leg.load_state_dict(state, strict=True)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    model.requires_grad_(False).eval()

    def predict(obs):
        x = torch.from_numpy(np.asarray(obs,dtype=np.float32))
        return model(x).squeeze(0).clamp(-1,1).numpy()
    return predict
