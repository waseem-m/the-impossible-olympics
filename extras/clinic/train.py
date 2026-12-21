"""Paired post-graduation training. Only practice rewards and stated PPO knobs vary."""
import argparse
from collections import Counter
import csv
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
from multiprocessing import get_context
from pathlib import Path
from time import monotonic, process_time

import mujoco
import numpy as np
import stable_baselines3 as sb
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from academy.environment import HOME, LESSONS
from academy.export import KEYS, fingerprint
from academy.projection import Students
from academy.train import Practice, STREAMS, SLOT, BATCH, sha
from academy.transfer import hash_parts
from running import WALK_XML

torch.set_num_threads(1)
PARENTS = (3301, 3302)


@dataclass(frozen=True)
class Recipe:
    clear: bool = False
    settle: bool = False
    noise: float = .10
    gamma: float = .993
    lam: float = .965
    rate: float = .00006


PILOT = {
    "practice": Recipe(), "clear": Recipe(clear=True), "settle": Recipe(settle=True),
    "both": Recipe(True, True), "wide": Recipe(True, True, noise=.25),
    "credit": Recipe(True, True, gamma=.997, lam=.985),
}


def settle_units(previous, current, location, velocity, tilt, rotation):
    dx = min(location + 3., current) - max(location, previous)
    if dx <= 0:
        return 0.
    return 285. * dx * math.exp(-.45*(velocity-3.)**2 - 4.*tilt**2 - .04*rotation**2)


class Clinic(Practice):
    def __init__(self, slots, seed, lane, recipe):
        super().__init__(["race"] * slots, seed, lane, 2)
        self.recipe = recipe
        self.totals = Counter()

    def begin(self, *args, **kwargs):
        self.furthest = 0.
        return super().begin(*args, **kwargs)

    def step(self, action):
        old_hits, old_clean, passed = len(self.hits), self.pass_clean, self.next
        obs, base, terminal, cut, info = super().step(action)
        contact = len(self.hits) - old_hits
        clean = self.pass_clean - old_clean
        clear = 240.*clean - 320.*contact
        settle = 0.
        if passed > 0 and not self.fallen:
            q, v = self.data.qpos, self.data.qvel
            settle = settle_units(self.furthest, self.x, self.bars[passed-1][0], v[0], q[2], v[2])
        self.furthest = max(self.furthest, self.x)
        self.totals["contact"] += contact
        self.totals["clean"] += clean
        self.totals["settle"] += settle
        extra = self.recipe.clear * clear + self.recipe.settle * settle
        return obs, float(base + .06 * extra), terminal, cut, info


def start_model(env, recipe, seed, kind=sb.PPO):
    net = dict(net_arch=dict(pi=[64, 64], vf=[64, 64]), activation_fn=torch.nn.Tanh,
               log_std_init=math.log(recipe.noise), optimizer_kwargs=dict(eps=1e-5))
    cfg = dict(n_steps=BATCH//STREAMS, batch_size=256, n_epochs=7, learning_rate=recipe.rate,
               gamma=recipe.gamma, gae_lambda=recipe.lam, clip_range=.2, ent_coef=0., vf_coef=.5,
               max_grad_norm=.5, normalize_advantage=False, seed=seed, device="cpu", use_sde=False)
    model = kind("MlpPolicy", env, policy_kwargs=net, **cfg)
    assert model.n_envs == STREAMS and model.clip_range(1.) == .2 and model.clip_range_vf is None
    assert model.target_kl is None and not model.policy.squash_output and model.device.type == "cpu"
    assert model.lr_schedule(0.) == model.lr_schedule(1.) == recipe.rate
    for k, v in cfg.items():
        if k not in ("clip_range", "device", "learning_rate"):
            assert getattr(model, k) == v
    assert model.policy.optimizer.defaults["eps"] == 1e-5
    return model, cfg


def inherit(model, path, proof):
    weights = torch.load(path, weights_only=True, map_location="cpu")
    expected = fingerprint([weights[k].numpy() for k in KEYS])
    assert expected == proof["mean_sha256"]
    def critic(k):
        return k != "log_std" and k not in KEYS
    state = model.policy.state_dict()
    before = hash_parts(state, critic)
    for k in KEYS:
        state[k] = weights[k]
    model.policy.load_state_dict(state, strict=True)
    after = model.policy.state_dict()
    assert all(torch.equal(after[k], weights[k]) for k in KEYS)
    assert hash_parts(after, critic) == before and not model.policy.optimizer.state
    return before


def name(source, parent, arm):
    return f"{source}-{parent}-{arm}"


def fit(job):
    root, source, parent, arm, recipe, marks, offset = job
    out = root / name(source, parent, arm)
    out.mkdir(parents=True, exist_ok=False)
    start, cpu = monotonic(), process_time()
    new, slots = offset + parent, marks[-1]
    env = DummyVecEnv([lambda i=i: Clinic(slots, new, i, recipe) for i in range(STREAMS)])
    metrics = ("approx_kl", "clip_fraction", "std", "policy_gradient_loss", "value_loss")

    class Capture(sb.PPO):
        def train(self):
            k = self.num_timesteps // BATCH
            assert self.rollout_buffer.full and np.isfinite(self.rollout_buffer.returns).all()
            super().train()
            assert self._n_updates == k*7
            m = [self.logger.name_to_value["train/"+t] for t in metrics]
            assert np.isfinite(m).all()
            if self.num_timesteps % SLOT == 0:
                slot = self.num_timesteps // SLOT
                agg = sum((e.stats for e in env.envs), Counter())
                scores = sum((e.totals for e in env.envs), Counter())
                for e in env.envs:
                    e.stats.clear()
                    e.totals.clear()
                writer.writerow([slot, round(monotonic()-start, 3), agg["episodes"], agg["falls"],
                                 agg["passages"], scores["contact"], scores["clean"],
                                 scores["settle"], np.mean(abs(self.rollout_buffer.actions)>1.), *m])
                log.flush()
                if slot in marks:
                    torch.save(self.policy.state_dict(), out / f"{slot}.pt")
                    print(out.name, slot, round(monotonic()-start, 1), flush=True)

    model, settings = start_model(env, recipe, new, Capture)
    with Students(seed=parent) as bank:
        path, proof = bank.source(source, 128)
        other = inherit(model, path, proof)
    rng = sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
    np.testing.assert_allclose(model.policy.log_std.detach().exp().numpy(), recipe.noise, rtol=1e-6)
    torch.save(model.policy.state_dict(), out / "0.pt")
    setup = dict(parent=parent, source=source, proof=proof, recipe=asdict(recipe), marks=marks,
                 settings=settings, arm=arm, critic=other, stream=rng, torch=torch.__version__,
                 sb3=sb.__version__, mujoco=mujoco.__version__, numpy=np.__version__,
                 code=sha(Path(__file__)), xml=sha(WALK_XML),
                 originals={k:sha(HOME / k) for k in ("train.py", "environment.py", "exam.py")})
    (out / "setup.json").write_text(json.dumps(setup, indent=2))
    with (out / "progress.csv").open("x") as log:
        writer = csv.writer(log, lineterminator="\n")
        writer.writerow(["slot", "seconds", "episodes", "falls", "passages", "hits", "clean_proxy",
                         "settle_proxy", "last_saturation", *metrics])
        model.learn(slots * SLOT)
    assert model.num_timesteps == slots * SLOT
    assert all(e.counter == slots*SLOT//STREAMS for e in env.envs)
    assert all(e.presented[LESSONS.index("race")] == e.counter for e in env.envs)
    complete = dict(decisions=slots*SLOT, updates=model.num_timesteps//BATCH, cpu=round(process_time()-cpu, 3),
                    seconds=round(monotonic()-start, 3), setup=sha(out / "setup.json"),
                    progress=sha(out / "progress.csv"), weights={s:sha(out / f"{s}.pt") for s in marks})
    (out / "complete.json").write_text(json.dumps(complete, indent=2))
    env.close()
    return out.name, complete["seconds"]


def run(root, sources, parents, arms, marks, offset, workers):
    assert marks[0] == 0 and marks == tuple(sorted(set(marks))) and len(marks) > 1
    jobs = [(root, source, parent, arm, recipe, marks, offset)
            for parent in parents for source in sources for arm, recipe in arms.items()]
    dirs = [root / name(*j[1:4]) for j in jobs]
    assert len(set(dirs)) == len(dirs) > 0 and not any(d.exists() for d in dirs)
    with get_context("fork").Pool(workers) as pool:
        for result in pool.imap_unordered(fit, jobs):
            print("complete", *result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    run(a.dest, ["academy"], PARENTS, PILOT, (0, 16, 32), 620000, a.workers)
