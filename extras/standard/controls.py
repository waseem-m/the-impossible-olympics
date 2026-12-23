"""PPO continuation controls. Preserve original recipes, teacher direction and action draws."""

from argparse import ArgumentParser
from functools import lru_cache
from hashlib import sha256
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from time import process_time, monotonic

import numpy as np
import torch
from torch.nn import functional as F
import stable_baselines3 as sb
from stable_baselines3.common.vec_env import DummyVecEnv

from archive_store import bind, GIB
from .files import EXTRAS, KEYS, LATE, OUT, SLOT, SOURCE, data, deps, dump, read, sha, table, weight
from . import priority, catalog, restore
import practice

deps()
from teacher import proximal as p, relay as r

LOCAL = OUT / "fit-logs"
BULK = OUT / "continuations"
EXTRA = ("cautious", "tether", "critic")
HISTORY = "historical"
SEEDS = catalog.PRACTICE
POLICY = dict(
    net_arch=dict(pi=[64, 64], vf=[64, 64]), activation_fn=torch.nn.Tanh, optimizer_kwargs=dict(eps=1e-5)
)


class Original64(p.Phase):
    """Academy-native inputs and race reward for the 64-input replication."""

    def __init__(self, seed, lane):
        super().__init__(seed, lane)
        self.observation_space = self.body.observation_space

    def reset(self, *, seed=None, options=None):
        p.gym.Env.reset(self, seed=seed)
        key = p.initial(self.source, self.lane, self.episodes)
        self.episodes += 1
        return self.body.begin("race", key), {}

    def step(self, action):
        n = len(self.body.hits)
        o, reward, end, truncated, info = self.body.step(action)
        self.commands += 1
        self.falls += int(self.body.fallen)
        self.contacts += len(self.body.hits) - n
        self.completed += int(end)
        assert not truncated
        return o, reward, end, truncated, info


def tether(policy, teacher):
    params = dict(policy.named_parameters())
    return 0.5 * sum((params[k] - teacher[k]).square().sum() for k in r.ACTOR)


class Controlled(sb.PPO):
    """Same clipped PPO terms and minibatches as teacher.proximal.Learner."""

    def train(self):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        eps = self.clip_range(self._current_progress_remaining)
        b = self.rollout_buffer
        assert b.full and np.isfinite(b.returns).all() and eps == 0.16 and not self.ent_coef
        stream = sha256(b.observations.tobytes() + b.actions.tobytes() + b.rewards.tobytes()).hexdigest()
        points = []
        for _ in range(self.n_epochs):
            for u in b.get(self.batch_size):
                v, lp, ent = self.policy.evaluate_actions(u.observations, u.actions)
                adv = (u.advantages - u.advantages.mean()) / (u.advantages.std() + 1.0e-8)
                ratio = torch.exp(lp - u.old_log_prob)
                pg = -torch.minimum(adv * ratio, adv * ratio.clamp(1.0 - eps, 1.0 + eps)).mean()
                val = F.mse_loss(u.returns, v.flatten())
                if self.mode == "tether":
                    aux = tether(self.policy, self.guide)
                elif self.mode in ("copy", "ppd", "anchor"):
                    loc = self.policy.action_dist.distribution.loc
                    kl = p.forward_kl(self.guide, loc, u.observations, self.policy.log_std)
                    base, ppd = p.auxiliary(kl, ratio, eps)
                    _, a, w = p.MULTIPLIER[self.mode]
                    aux = a * base + w * ppd
                else:
                    aux = pg.new_zeros(())
                loss = float(self.mode != "copy") * pg + aux + self.vf_coef * val
                self.policy.optimizer.zero_grad()
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()
                points.append([x.item() for x in (pg, val, aux, norm)])
            self._n_updates += 1
        assert len(points) == 24 and np.isfinite(points).all()
        self.history.append(
            dict(
                update=self.num_timesteps // p.SIZE,
                stream=stream,
                pg=np.mean(points, 0)[0],
                critic=np.mean(points, 0)[1],
                penalty=np.mean(points, 0)[2],
                gradient=np.mean(points, 0)[3],
                lr=self.policy.optimizer.param_groups[0]["lr"],
                spread=self.policy.log_std.exp().mean().item(),
                reward=b.rewards.mean(),
                saturate=np.mean(abs(b.actions) > 1),
            )
        )


def common(mode, seed, late, early):
    assert mode in (*EXTRA, *p.METHODS)
    cls = p.Phase if late[KEYS[0]].shape[1] == 413 else Original64
    env = DummyVecEnv([lambda j=j: cls(seed, j) for j in range(8)])
    settings = dict(p.SETTINGS)
    if mode == "cautious":
        settings["learning_rate"] = 2.0e-6
    model = Controlled("MlpPolicy", env, seed=seed, policy_kwargs=POLICY, **settings)
    assert all(getattr(model, k) == v for k, v in settings.items() if k not in ("device", "clip_range"))
    assert model.n_envs == 8 and model.device.type == "cpu" and model.clip_range(0.1) == 0.16
    state = model.policy.state_dict()
    if mode == "critic":
        state.update(late)
    else:
        state.update({k: late[k] for k in r.ACTOR})
    model.policy.load_state_dict(state, strict=True)
    model.guide = {k: early[k] for k in r.ACTOR}
    model.mode = mode
    model.history = []
    return model, settings


def resume(seed):
    folder = restore.ready("historical")
    cfg = read(folder / "config.json")
    recipe = cfg["cfg"]
    opts = dict(cfg["args"], seed=seed, learning_rate=recipe["floor"])
    env = DummyVecEnv([lambda: practice.training_env(recipe) for _ in range(recipe["streams"])])
    assert env.observation_space.shape == (413,) and env.num_envs == 8
    model = sb.PPO("MlpPolicy", env, policy_kwargs=dict(POLICY, log_std_init=-0.5), **opts)
    model.policy.load_state_dict(weight(folder / "1792.pt"), strict=True)
    snapshot = weight(folder / "adam.pt")
    model.policy.optimizer.load_state_dict(snapshot["optimizer"])
    model._n_updates = snapshot["updates"]
    model.num_timesteps = snapshot["steps"]
    assert snapshot["optimizer_steps"] == p.signature(model)["optimizer_steps"] == 86016
    assert model.policy.optimizer.param_groups[0]["lr"] == recipe["floor"] == 3.3e-6
    assert model.num_timesteps == 7340032 and model._n_updates == 10752
    model.history = []
    return model, opts


def source(s):
    return SOURCE / "cadence/long" / f"{s}.pt"


def folder(group, mode, seed):
    return LOCAL / group / f"{mode}-{seed}"


def receipt(group, mode, seed):
    d = folder(group, mode, seed)
    doc = read(d / "receipt.json")
    assert (doc["group"], doc["mode"], doc["seed"]) == (group, mode, seed)
    assert doc["code"] == sha(Path(__file__)) and doc["design"] == restore.SCHEDULE
    assert (
        doc["steps"] == SLOT and doc["after"]["optimizer_steps"] - doc["before"]["optimizer_steps"] == 384
    )
    assert sha(d / "policy.pt") == doc["actor"] and sha(d / "optimizer.pt") == doc["adam"]
    assert doc["log"] == (sha(d / "log.csv") if doc["stream"] else "")
    return doc


def save(folder, name, obj):
    path = BULK / folder.relative_to(LOCAL) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        torch.save(obj, f)
    (folder / name).symlink_to(path)
    return sha(path)


def fit(job):
    group, mode, seed, start, teacher = job
    priority.guard()
    d = folder(group, mode, seed)
    if (d / "receipt.json").exists():
        return receipt(group, mode, seed)
    d.mkdir(parents=True, exist_ok=False)
    wall, cpu = monotonic(), process_time()
    late, early = weight(start), weight(teacher)
    model, settings = resume(seed) if mode == HISTORY else common(mode, seed, late, early)
    before = p.signature(model)
    assert before["actor"] == p.tensors_digest(late[k] for k in r.ACTOR)
    assert before["optimizer_steps"] == (86016 if mode == HISTORY else 0)
    rng = sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
    old_steps = model.num_timesteps
    model.learn(SLOT, reset_num_timesteps=mode != HISTORY)
    assert model.num_timesteps - old_steps == SLOT
    after = p.signature(model)
    assert after["optimizer_steps"] == before["optimizer_steps"] + 384
    stream = ""
    log = ""
    if mode != HISTORY:
        assert len(model.history) == 16 and all(e.commands == 4096 for e in model.env.envs)
        stream = model.history[0]["stream"]
        table(d / "log.csv", model.history)
        log = sha(d / "log.csv")
    model.env.close()
    actor = save(d, "policy.pt", model.policy.state_dict())
    adam = save(d, "optimizer.pt", model.policy.optimizer.state_dict())
    meta = dict(
        group=group,
        mode=mode,
        seed=seed,
        before=before,
        after=after,
        rng=rng,
        start=sha(start),
        teacher=sha(teacher),
        stream=stream,
        log=log,
        actor=actor,
        adam=adam,
        steps=SLOT,
        updates=384,
        queries=196608 if mode in ("anchor", "ppd", "copy") else 0,
        cpu=process_time() - cpu,
        wall=monotonic() - wall,
        settings=settings,
        code=sha(Path(__file__)),
        design=restore.SCHEDULE,
        vendor=sha(EXTRAS / "vendor/stable_baselines3/ppo/ppo.py"),
        sb3=sb.__version__,
        torch=str(torch.__version__),
        numpy=np.__version__,
        trainer=sha(Path(p.__file__)),
        body=sha(EXTRAS / "academy/environment.py"),
    )
    dump(d / "receipt.json", meta)
    return meta


@lru_cache(1)
def original():
    d = catalog.VED / "rematch"
    proof = read(d / "receipt.json")
    assert sha(d / "practice.csv") == proof["curves"]
    traces = {v["run"]: v["stream"] for v in data(d / "practice.csv") if v["rollout"] == "1"}
    return {
        v["seed"]: dict(v, stream=traces[f'late-ppo-{v["seed"]}'])
        for v in proof["studies"]
        if v["method"] == "ppo" and v["init"] == "late"
    }


def prove(v):
    ref = original()[v["seed"]]
    assert v["before"]["actor"] == ref["before"]["actor"]
    if v["mode"] != HISTORY:
        assert v["stream"] == ref["stream"] and v["rng"] == ref["rng"]
        assert (v["before"]["critic"] == ref["before"]["critic"]) == (v["mode"] != "critic")
    if v["mode"] == "ppo":
        assert v["after"] == ref["after"], (v["after"], ref["after"])


def entry(group, mode, seed, start, prior, base, root, view, target):
    d = folder(group, mode, seed)
    v = receipt(group, mode, seed)
    assert sha(start) == v["start"]
    if group == "controls":
        prove(v)
    for k, f in enumerate((start, d / "policy.pt")):
        yield catalog.row(
            base,
            mode,
            seed,
            k,
            view,
            weight(f),
            f,
            prior,
            k * SLOT,
            "endpoint",
            root,
            target=target + k * SLOT * int(mode != HISTORY),
            updates=v["updates"] * k,
            cpu=v["cpu"] if k else "",
            wall=v["wall"] if k else "",
            queries=k * v["queries"],
        )


def entries():
    for mode, seed in product((*EXTRA, HISTORY), SEEDS):
        yield from entry(
            "controls",
            mode,
            seed,
            source(1792),
            LATE,
            "controls",
            "bound/six-11821",
            "spring:cadence/long",
            0,
        )


def jobs(modes, group="controls"):
    return [(group, m, s, source(1792), source(1280)) for s, m in product(SEEDS, modes)]


def execute(work, workers, validate):
    priority.guard()
    bind(BULK, expected=GIB // 4)
    assert 1 <= workers <= 16
    with get_context("fork").Pool(workers) as pool:
        for doc in pool.imap_unordered(fit, work):
            validate(doc)
            print("Verified", doc["group"], doc["mode"], doc["seed"], flush=True)


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument("part", choices=("parity", "common", "resume"))
    a.add_argument("--workers", type=int, default=6)
    args = a.parse_args()
    if args.part == "parity":
        execute(jobs(("ppo",), "parity")[:1], 1, prove)
    else:
        prove(receipt("parity", "ppo", SEEDS[0]))
        execute(jobs(EXTRA if args.part == "common" else (HISTORY,)), args.workers, prove)
