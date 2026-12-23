"""Learn a motor correction from the body's recent transitions.

The sim stores all 147 native readings. The learner gets kinematics, time
remaining and copies of its own issued commands. Law labels enter losses only.
"""
from hashlib import sha256
from functools import lru_cache
import math
import numpy as np
import torch as t
from torch import nn
from torch.nn import functional as F
from . import course as c

ARMS = ("ppo", "coach", "copy", "label")
WINDOW = 16
LANES, STEPS, EPOCHS, BATCH = 8, 256, 6, 256
SIZE = LANES * STEPS
GAMMA, LAMBDA, CLIP = .9965, .984, .16
SENSORS = 26
DELTA = np.array([9, 6, 4, 3, 3, 3, 3, 3, 3, 18.75, 37.5], dtype=np.float32)
WIDTH = SENSORS + 6 + len(DELTA)
DEVICE = "cpu"


@lru_cache(1)
def source():
    return t.load(c.PARENT, map_location=DEVICE, weights_only=True)


@t.no_grad()
def candidates(b):
    """Unclipped raw means of four hypotheses. The real law is NOT an argument."""
    p = source()
    x = t.from_numpy(c.possibilities(b))
    solo = x.ndim == 2

    def forward(v):
        for k in ("mlp_extractor.policy_net.0", "mlp_extractor.policy_net.2"):
            v = F.linear(v, p[k + ".weight"], p[k + ".bias"]).tanh()
        return F.linear(v, p["action_net.weight"], p["action_net.bias"])

    if solo:
        # Preserve unbatched playback of historical networks.
        return t.cat([forward(v[None]) for v in x])
    return forward(x)


class History:
    def __init__(self, b):
        self.frames = np.zeros((*b.shape[:-1], WINDOW, WIDTH), np.float32)
        self.b = b.copy()

    def push(self, next_body, requested):
        # Include the issued six torques, never d.ctrl after physical attenuation.
        delta = np.concatenate((next_body[..., 8:17] - self.b[..., 8:17],
                                next_body[..., 18:20] - self.b[..., 18:20]), axis=-1)
        self.frames[..., :-1, :] = self.frames[..., 1:, :].copy()
        self.frames[..., -1, :] = np.concatenate((
            self.b, requested, (delta * DELTA).clip(-4, 4),
        ), axis=-1)
        self.b = next_body.copy()


class Net(nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.actor = actor
        self.net = nn.Sequential(
            nn.Linear(WIDTH, 48), nn.Tanh(), nn.Linear(48, 32), nn.Tanh(),
        )
        self.head = nn.Sequential(
            nn.Linear(3*32 + SENSORS, 48), nn.Tanh(), nn.Linear(48, 3 if actor else 1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, b, h):
        z = self.net(h)
        features = t.cat([b, z[..., -1, :], z[..., -4:, :].mean(-2), z.mean(-2)], dim=-1)
        output = self.head(features)
        return 1.25 * output.tanh() if self.actor else output.squeeze(-1)


def combine(means, w):
    return means[..., 0, :] + (
        w[..., :, None] * (means[..., 1:, :] - means[..., :1, :])
    ).sum(-2)


def fingerprint(arrays):
    h = sha256()
    for a in arrays:
        h.update(np.asarray(a).tobytes())
    return h.hexdigest()


def logp(mu, sigma, actions):
    # Same constant and spreads at all updates. Score sampled commands before clipping.
    return (-0.5 * ((actions - mu) / sigma).square() - sigma.log()
            - 0.5 * math.log(2 * math.pi)).sum(-1)


def losses(arm, means, weights, world, advantage, old_log, u, sigma):
    assert arm in ARMS
    mu = combine(means, weights)
    ratio = (logp(mu, sigma, u) - old_log).exp()
    adv = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
    clipped = ratio.clamp(1 - CLIP, 1 + CLIP)
    pg = -t.minimum(ratio * adv, clipped * adv).mean()
    target = means[t.arange(len(world)), world]
    kl = .5 * ((mu - target) / sigma).square().sum(-1).mean()
    tag = (weights - F.one_hot(world, 4)[:, 1:]).square().sum(-1).mean()
    # Include both auxiliary graphs and the policy gradient in every arm.
    loss = pg * (arm != "copy") + .02 * kl * (arm in ("coach", "copy")) + tag * (arm == "label")
    return loss, t.stack((pg, kl, tag, (ratio != clipped).float().mean()))


@t.no_grad()
def gae(rewards, v, last, dones):
    out = t.empty_like(v)
    acc = 0.
    for i in reversed(range(len(v))):
        live = 1. - dones[i]
        diff = rewards[i] + GAMMA * live * last - v[i]
        acc = diff + GAMMA * LAMBDA * live * acc
        out[i] = acc
        last = v[i]
    return out


def scenario(seed, lane, episode):
    """Same sequence per lane across arms. Finishing and falling affect time spent."""
    assert seed > 0 and 0 <= lane < LANES and 0 <= episode < 10000
    block, i = divmod(episode, 3)
    world = int(np.random.default_rng([456, seed, lane, block]).permutation([1, 2, 3])[i])
    key = 1000000000 + seed*100000 + lane*10000 + episode
    g = np.random.default_rng([877, key])
    a = int(g.integers(125, 501))
    b = a + int(g.integers(375, 876))
    return key, ((0, 0), (a, world), (b, 0))


class Practice:
    def __init__(self, seed):
        self.seed = seed
        self.races = [c.environment() for _ in range(LANES)]
        self.count = [0] * LANES
        self.history = History(np.stack([self.restart(i) for i in range(LANES)]))
        self.noise = t.Generator().manual_seed(100_000 + seed)
        self.sigma = source()["log_std"].exp()
        self.onsets = np.zeros(4, dtype=int)
        self.finish = self.fall = 0

    def restart(self, i):
        key, plan = scenario(self.seed, i, self.count[i])
        self.count[i] += 1
        return c.body(c.reset(self.races[i], key, plan))

    @t.no_grad()
    def collect(self, actor, value, steps=STEPS):
        h = self.history
        batches = []
        for j in range(steps):
            b, frames = t.from_numpy(h.b), t.from_numpy(h.frames.copy())
            means = candidates(h.b)
            mu = combine(means, actor(b, frames))
            u = mu + self.sigma * t.randn(mu.shape, generator=self.noise)
            request = u.clamp(-1, 1).numpy()
            nxt, rew, ended, labels = [], [], [], []
            for i, e in enumerate(self.races):
                labels.append(e.w)
                if e.t and e.t in e.schedule:
                    self.onsets[e.w] += 1
                obs, r, done, _, _ = e.step(request[i])
                rew.append(.01 * r)
                nxt.append(c.body(obs))
                ended.append(done)
                if done:
                    self.finish += int(not e.fallen)
                    self.fall += int(e.fallen)
            batches.append((b, frames, means, u, logp(mu, self.sigma, u),
                            t.tensor(labels), value(b, frames),
                            t.tensor(rew, dtype=t.float32), t.tensor(ended, dtype=t.float32)))
            h.push(np.stack(nxt), request)
            for i, done in enumerate(ended):
                if done:
                    h.b[i] = self.restart(i)
                    h.frames[i].fill(0)
        # b points at the preceding array. History.push always takes a new copy.
        items = [t.stack(v) for v in zip(*batches)]
        last = value(t.from_numpy(h.b), t.from_numpy(h.frames))
        adv = gae(items[-2], items[-3], last, items[-1])
        return [x.flatten(0, 1) for x in (*items[:6], adv, adv + items[-3], *items[-2:])]

    def close(self):
        for e in self.races:
            e.close()


def setup(seed):
    t.set_num_threads(1)
    t.manual_seed(seed)
    actor, value = Net(True), Net(False)
    opts = [t.optim.Adam(model.parameters(), lr=.001, eps=1e-5) for model in (actor, value)]
    return actor, value, opts, t.Generator().manual_seed(200_000 + seed)


def update(arm, batch, actor, value, opts, generator):
    result = []
    sigma = source()["log_std"].exp()
    n = len(batch[0])
    assert n % BATCH == 0
    for epoch in range(EPOCHS):
        for idx in t.randperm(n, generator=generator).split(BATCH):
            b, frames, means, u, old, law, adv, target = [arr[idx] for arr in batch[:8]]
            w = actor(b, frames)
            loss, stats = losses(arm, means, w, law, adv, old, u, sigma)
            vf = (value(b, frames) - target).square().mean()
            for opt, model, objective in zip(opts, (actor, value), (loss, vf)):
                opt.zero_grad(set_to_none=True)
                objective.backward()
                nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
                opt.step()
            result.append((*stats.detach().tolist(), vf.item()))
    assert np.isfinite(result).all()
    return dict(zip(("pg", "kl", "tag", "clip", "vf"), np.mean(result, axis=0)))
