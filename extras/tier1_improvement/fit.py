"""Isolated Earth-only short PPO fits with the Tier 1 physics and rollout contract."""
from pathlib import Path
import math
import time

import numpy as np
import stable_baselines3 as sb
import torch
from stable_baselines3.common.vec_env import DummyVecEnv

from archive_store import capacity
from athlete_audit.benchmark import ROOT, reader
from tier1.common import of_state, read, save, sha, stamp, store_state, versions
from tier1.lane import Lane
from tier1.train import account, restore, settings, snapshot

REG = read(Path(__file__).with_name("registration.json"))
AGES = REG["ages"]
ACTOR = tuple(f"{layer}.{p}" for layer in
              ("mlp_extractor.policy_net.0", "mlp_extractor.policy_net.2", "action_net")
              for p in ("weight", "bias"))


class NativeLane(Lane):
    """Same Tier 1 simulator and reward, with the historical Earth sensor."""
    def __init__(self, seed, lane, record, first=0):
        super().__init__("biped", "T1", seed, lane, first=first)
        self.sensor, native_reader = reader(record, self, 20, running=True)
        self.observation_space = native_reader.observation_space

    def obs(self):
        return self.sensor()


class Learner(sb.PPO):
    def train(self):
        age, remainder = divmod(self.num_timesteps, 3000)
        ages = getattr(self, "checkpoint_ages", AGES)
        assert not remainder and age <= ages[-1]
        if age % 5 == 0:
            account(self)
        buffer = self.rollout_buffer
        assert np.isfinite(buffer.returns).all()
        begin = time.monotonic()
        super().train()
        self.audit["optimizer_s"] += time.monotonic() - begin
        assert self._n_updates == self.n_epochs * age
        metrics = {}
        for key in ("value_loss", "policy_gradient_loss", "clip_fraction", "std",
                    "approx_kl", "explained_variance"):
            value = float(self.logger.name_to_value[f"train/{key}"])
            assert math.isfinite(value) or key == "explained_variance"
            metrics[key] = value if math.isfinite(value) else None
        self.audit["elapsed_s"] = self.before + time.monotonic() - self.started
        self.logs.append(dict(age=age, decisions=self.num_timesteps, reward=float(buffer.rewards.mean()),
                              raw_clip=float((np.abs(buffer.actions) > 1).mean()),
                              resets=int(buffer.episode_starts.sum()), **metrics))
        if age in ages:
            assert self.audit["used"] == [self.num_timesteps, 0, 0, 0]
            self.persist(age)

    def persist(self, age):
        capacity(self.path, expected=1 << 26)
        folder = self.path / f"age-{age:03}"
        if folder.exists():
            assert not (folder/"complete.json").exists()
            folder.rename(folder.with_name(f"{folder.name}-interrupted-{time.time_ns()}"))
        folder.mkdir()
        policy = store_state(folder/"policy.pt", self.policy.state_dict())
        save(folder/"updates.json", self.logs)
        self.logs.clear()
        resume = store_resume(folder/"resume.pt", self, age) if age else None
        save(folder/"complete.json", dict(policy=policy, resume=resume,
                                          updates=sha(folder/"updates.json"), age=age,
                                          elapsed_s=self.audit["elapsed_s"]))


def store_resume(path, model, age):
    from tier1.common import safe_write
    safe_write(path, lambda stream: torch.save(snapshot(model, age), stream))
    return sha(path)


def model_for(seed, gamma, lam, method, record=None, resume_at=0, *, learner=Learner, settings_override=None):
    first = resume_at // 5
    if record:
        parent_path = ROOT/record["path"]
        assert sha(parent_path) == record["checksum"]
        parent = torch.load(parent_path, weights_only=True, map_location="cpu")
        pi = [parent[ACTOR[i]].shape[0] for i in (0, 2)]
        env = DummyVecEnv([lambda i=i: NativeLane(seed, i, record, first) for i in range(6)])
    else:
        pi = [64, 64]
        env = DummyVecEnv([lambda i=i: Lane("biped", "T1", seed, i, first=first) for i in range(6)])
    kwargs = settings("biped", seed)
    kwargs.update(gamma=gamma, gae_lambda=lam)
    if settings_override is not None:
        kwargs.update(settings_override)
    lr, log_std = (.00006, math.log(.30)) if record else (.0001, -.5)
    model = learner("MlpPolicy", env, learning_rate=lr, **kwargs, policy_kwargs=dict(
        net_arch=dict(pi=pi, vf=pi), activation_fn=torch.nn.Tanh, log_std_init=log_std,
        optimizer_kwargs=dict(eps=1e-5)))
    p = model.policy
    with torch.no_grad():
        if not record:
            for network in (p.mlp_extractor.policy_net, p.mlp_extractor.value_net):
                network[0].weight[:, 18:21].zero_()
        if method == "warm":
            target = p.state_dict()
            for name in ACTOR:
                assert target[name].shape == parent[name].shape
                target[name] = parent[name]
            p.load_state_dict(target)
    for key, value in kwargs.items():
        if key not in ("device", "clip_range"):
            assert getattr(model, key) == value
    assert model.n_envs == 6 and model.device.type == "cpu" and model.clip_range(1.) == kwargs["clip_range"]
    assert model.rollout_buffer.gamma == gamma and model.rollout_buffer.gae_lambda == lam
    assert not p.squash_output and not p.optimizer.state
    assert p.optimizer.defaults["eps"] == 1e-5 and p.optimizer.defaults["lr"] == lr
    assert torch.allclose(p.log_std.detach(), torch.full_like(p.log_std, log_std))
    np.random.seed(seed + 1000)
    torch.manual_seed(seed + 2000)
    return model


def fit(job):
    spec, path, record, revision = job
    path.mkdir(parents=True, exist_ok=True)
    origin = {**spec, "versions": versions(), "code": revision, "parent": record}
    if (path/"origin.json").exists():
        assert origin == read(path/"origin.json")
    else:
        save(path/"origin.json", origin)
    if (path/"done.json").exists():
        return read(path/"done.json")
    completed = [age for age in AGES if (path/f"age-{age:03}"/"complete.json").exists()]
    assert completed == AGES[:len(completed)]
    resume_at = completed[-1] if completed else 0
    model = model_for(spec["seed"], spec["gamma"], spec["lambda"], spec["method"], record, resume_at)
    try:
        model.body, model.arm = "biped", "T1"
        model.origin, model.path, model.logs = origin, path, []
        model.audit = dict(poses="", worlds="", first="", falls=0, slots=0, switches=0,
                           used=[0]*4, unbroken=[0]*4, elapsed_s=0., optimizer_s=0.)
        if resume_at:
            folder = path/f"age-{resume_at:03}"
            assert sha(folder/"resume.pt") == read(folder/"complete.json")["resume"]
            restore(model, torch.load(folder/"resume.pt", weights_only=True))
        if not completed:
            model.persist(0)
        model.before, model.started = model.audit["elapsed_s"], time.monotonic()
        if resume_at < AGES[-1]:
            model.learn((AGES[-1]-resume_at)*3000, log_interval=None, reset_num_timesteps=False)
        assert model.num_timesteps == 900000 and model._n_updates == 3000
        done = dict(**spec, samples=model.num_timesteps, updates=model._n_updates//10,
                    optimizer_steps=model._n_updates*20, totals=model.audit, finished=stamp(),
                    final=of_state(model.policy.state_dict()))
        save(path/"done.json", done)
        return done
    finally:
        model.env.close()
