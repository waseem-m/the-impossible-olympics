"""Frozen selectors on complete simulated decision tables, never on future labels."""
import argparse
from pathlib import Path
from time import monotonic

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import torch
from torch.nn.functional import linear

from tier1 import sprint
from tier1.calibrate import selected
from tier1.common import (FORK, HERE, SEEDS, of_state, read, root, safe_write, save,
                          sha, stamp, store_state)
from tier1.obstacles import card, menu, source_actor
from tier1.train import fit, motor_dir

torch.set_num_threads(1)
LIVING = {"fit": (6430000, 192), "practice": (6440000, 48), "test": (6450000, 96)}


def group(body):
    start = 74101+(10 if body == "biped" else 0)
    return tuple(range(start, start+3))


def living(body):
    return root()/"living"/body


def obstacle_bank(body, split):
    entry = selected(body)
    if not entry:
        return
    d = living(body)/"bank"
    d.mkdir(exist_ok=True)
    path = source_actor(entry["parent"])
    cfg = card(entry["parent"])["cfg"]
    k0, n = LIVING[split]
    proofs = []
    for first in range(k0, k0+n, 12):
        f = d/f"{split}-{first}.json"
        if not f.exists():
            start, rows = monotonic(), []
            for k in range(first, first+12):
                scores, sensor = menu(body, path, cfg, k, entry["index"], check=k == first)
                rows.append(dict(key=k, outcomes=scores, observed=sensor.tolist()))
            save(f, dict(cases=rows, seconds=monotonic()-start, entrant=entry,
                         races=72, commands=sum(r["commands"] for u in rows for r in u["outcomes"])))
            print(stamp(), body, split, first, flush=True)
        proofs.append(dict(file=f.name, sha=sha(f)))
    if not (d/f"{split}.json").exists():
        save(d/f"{split}.json", dict(shards=proofs, body=body, choice=entry, source=sha(__file__)))


def obstacle_table(body, split):
    d = living(body)/"bank"
    meta = read(d/f"{split}.json")
    cases = []
    for item in meta["shards"]:
        f = d/item["file"]
        assert sha(f) == item["sha"]
        shard = read(f)
        assert shard["entrant"] == meta["choice"]
        cases.extend(shard["cases"])
    first, n = LIVING[split]
    assert [c["key"] for c in cases] == list(range(first, first+n))
    y = np.array([[r["legal"] for r in u["outcomes"]] for u in cases], float)
    ok = np.array([u["outcomes"][0]["reached"] for u in cases], bool)
    assert y.shape == (n, 6) and (np.ptp(y[~ok], axis=1) == 0).all()
    return dict(scores=y, sensors=np.asarray([u["observed"] for u in cases], "f"), active=ok,
                keys=np.arange(first, first+n))


def timing_view(sensor, law, j, mode):
    """Observer sits before the switch. Gauges and clock from the actor excluded."""
    x = np.zeros(28, "f")
    assert 1 <= law <= 3 and 0 <= j < 8
    x[j] = x[7+law] = 1.
    if mode == "state":
        x[11:] = sensor
    return x


class Attack(gym.Env):
    """One observed command at a time. No off-policy action values in the observation."""
    def __init__(self, bank, mode, normal):
        self.bank, self.mode, self.normal = bank, mode, normal
        self.one = mode == "layout"
        width = 17 if self.one else 28
        self.action_space = gym.spaces.Discrete(6 if self.one else 2)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (width,), np.float32)
        self.empty = np.zeros(width, np.float32)
        self.episodes = 0
        self.scheduled = np.zeros((1, 6) if self.one else (3, 9), int)
        self.laws = []

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.i = int(self.np_random.integers(len(self.bank["keys"])))
        self.j = 0
        if not self.one:
            if not self.laws:
                self.laws = list(self.np_random.permutation([1, 2, 3]))
            self.law = int(self.laws.pop())
        self.done = False
        return self.obs(), {}

    def obs(self):
        if self.one:
            return scale(self.bank["sensors"][self.i], self.normal)
        if not self.bank["active"][self.i, self.j]:
            return self.empty
        return timing_view(self.bank["sensors"][self.i, self.j], self.law, self.j, self.mode)

    def step(self, u):
        assert not self.done
        if self.one:
            choice = int(u) if self.bank["active"][self.i] else 0
            reward = 1.-self.bank["scores"][self.i, choice]
            self.scheduled[0, choice] += 1
        else:
            valid = self.bank["active"][self.i]
            if not valid[self.j]:
                choice = 8
            elif u:
                choice = self.j
            elif self.j == 7 or not valid[self.j+1]:
                choice = 8
            else:
                self.j += 1
                return self.obs(), 0., False, False, {}
            reward = -self.bank["scores"][self.i, self.law-1, choice, 0]/20.
            self.scheduled[self.law-1, choice] += 1
        self.done = True
        self.episodes += 1
        return self.empty, float(reward), True, False, {"choice": choice}


def scale(x, normal):
    return ((x-normal[0])/normal[1]).clip(-5, 5).astype("f")


class Selector:
    """Exact unbatched CPU deployment. No simulator or table access here."""
    def __init__(self, path):
        receipt = read(path/"done.json")
        self.mode = receipt["mode"]
        self.normal = np.array(receipt["normal"], "f")
        assert sha(path/"policy.pt") == receipt["weights"]
        d = torch.load(path/"policy.pt", weights_only=True)
        self.layers = [(d[p+".weight"], d[p+".bias"])
                       for p in ("mlp_extractor.policy_net.0", "mlp_extractor.policy_net.2", "action_net")]

    def __call__(self, sensor, law=None, j=None):
        x = scale(sensor, self.normal) if self.mode == "layout" else timing_view(sensor, law, j, self.mode)
        v = torch.from_numpy(x)[None]
        for i, (w, b) in enumerate(self.layers):
            v = linear(v, w, b)
            if i < 2:
                v = v.tanh()
        assert torch.isfinite(v).all()
        return int(v.argmax())


def actions(bank, rule):
    if rule.mode == "layout":
        return np.array([rule(x) if valid else 0 for x, valid in zip(bank["sensors"], bank["active"])])
    samples = np.full((len(bank["keys"]), 3), 8, dtype=int)
    for i, rows in enumerate(bank["sensors"]):
        for law in range(1, 4):
            for j in range(8):
                if not bank["active"][i, j]:
                    break
                if rule(rows[j], law, j):
                    samples[i, law-1] = j
                    break
    return samples


def opponent(body, seed, mode="state"):
    if mode == "layout":
        assert seed in group(body)
        return living(body)/f"rival-{seed}"
    return sprint.directory(body, seed)/mode


def teach(body, seed, mode):
    layout = mode == "layout"
    if layout:
        if selected(body) is None:
            return
        rng = seed
        d = living(body)
        bank, validation = [obstacle_table(body, x) for x in ("fit", "practice")]
        mean = bank["sensors"].mean(0)
        std = np.maximum(.001, bank["sensors"].std(0))
        normal = np.array([mean, std], "f")
        fixed = int(validation["scores"].mean(0).argmin())
        median = float(np.median(bank["sensors"][:, 8]))
    else:
        if sprint.parent(body, seed) is None:
            return
        rng = 73101+SEEDS[body].index(seed)+(10 if body == "biped" else 0)
        d = sprint.directory(body, seed)
        bank, validation = [sprint.table(d/"bank", x) for x in ("fit", "practice")]
        normal = np.empty(0, "f")
        fixed = validation["scores"][..., 0].mean(0).argmin(-1).tolist()
        median = None
    out = opponent(body, seed, mode)
    if (out/"done.json").exists():
        return
    out.mkdir(exist_ok=True, parents=True)
    n, size, updates = (16, 32, 64) if layout else (32, 64, 80)
    t = monotonic()
    vec = DummyVecEnv([lambda: Attack(bank, mode, normal) for _ in range(n)])
    history = []

    class Challenge(PPO):
        def train(self):
            super().train()
            i = self.num_timesteps//(n*size)
            metrics = {k: float(self.logger.name_to_value["train/"+k]) for k in
                       ("value_loss", "policy_gradient_loss", "clip_fraction", "entropy_loss", "approx_kl")}
            assert np.isfinite(list(metrics.values())).all()
            history.append(dict(epoch=i, rewards=float(self.rollout_buffer.rewards.sum()),
                                episodes=sum(e.episodes for e in self.env.envs), **metrics))
            if i == updates//2 and not (out/"half.pt").exists():
                store_state(out/"half.pt", self.policy.state_dict())

    settings = dict(learning_rate=.001, gamma=1., gae_lambda=1., n_steps=size,
                    n_epochs=4 if layout else 6, batch_size=128 if layout else 256,
                    normalize_advantage=True, clip_range=.2, vf_coef=.5, max_grad_norm=.5,
                    ent_coef=.01 if layout else .005, seed=rng, device="cpu")
    model = Challenge("MlpPolicy", vec, **settings, policy_kwargs=dict(net_arch=dict(pi=[32, 32], vf=[32, 32])))
    if not layout:
        with torch.no_grad():
            model.policy.action_net.bias[1] = -1.9
    init = of_state(model.policy.state_dict())
    model.learn(n*size*updates, log_interval=None)
    distribution = sum(e.scheduled for e in vec.envs)
    if not layout:
        assert max(np.ptp(e.scheduled.sum(axis=1)) for e in vec.envs) <= 1
    state = model.policy.state_dict()
    weights = store_state(out/"policy.pt", state)
    save(out/"updates.json", history)
    save(out/"done.json", dict(seed=rng, mode=mode, settings=settings, seconds=monotonic()-t,
                               steps=model.num_timesteps, settings_source=sha(__file__), init=init,
                               optimizer_steps=model._n_updates*n*size//model.batch_size, weights=weights,
                               normal=normal.tolist(), fixed=fixed, median=median,
                               practice=sha(d/"bank/practice.json"), training=sha(d/"bank/fit.json"),
                               distribution=distribution.tolist(), updates=sha(out/"updates.json")))
    frozen = Selector(out)
    for i in range(16):
        x = bank["sensors"][i] if layout else bank["sensors"][i, 0]
        inp = scale(x, normal) if layout else timing_view(x, 2, 0, mode)
        assert int(model.predict(inp, deterministic=True)[0]) == frozen(x, 2, 0)
    vec.close()


def refine(body, seed, arm):
    parent = sprint.parent(body, seed)
    if not parent:
        return
    rule = opponent(body, seed)
    record = read(rule/"done.json")
    assert record["mode"] == "state"
    fit(body, arm, seed, motor_dir(body, arm, seed), parent=parent,
        rival=Selector(rule) if arm == "T8" else None,
        rival_hash=record["weights"] if arm == "T8" else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("body", choices=SEEDS)
    p.add_argument("task", choices=("catalogue", "layout", "state", "clock", *FORK))
    p.add_argument("seed", type=int, nargs="?")
    a = p.parse_args()
    if a.task == "catalogue":
        for split in ("fit", "practice"):
            obstacle_bank(a.body, split)
    elif a.task in FORK:
        refine(a.body, a.seed, a.task)
    else:
        teach(a.body, a.seed, a.task)
