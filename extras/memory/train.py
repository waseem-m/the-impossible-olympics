"""A matched auxiliary actor loss for the Academy's Gaussian PPO.

The update specializes the project's vendored stable_baselines3/ppo/ppo.py
(MIT, see ../vendor/stable_baselines3-LICENSE). Keep the original code intact.
"""
import argparse
from collections import Counter
import copy
import csv
import hashlib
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
from torch import nn

from academy import timetable
from academy.environment import LESSONS, HOME
from academy.train import BATCH, STREAMS, SLOT, Practice, sha
from running import WALK_XML

PILOT = {"plain": 0., "light": .3, "medium": 3., "heavy": 30.}
PILOT_SEEDS = (4001, 4002)
SLOTS = 384
UPDATES = SLOT // BATCH
MINI = 256
EPOCHS = 7
STEPS = EPOCHS * BATCH // MINI
REMIND = 64
ROLLS = 4
torch.set_num_threads(1)


def rate(remaining):
    return .00004 + (.00022 - .00004) * min(1., remaining / .5)


def actor_mean(policy):
    return nn.Sequential(policy.mlp_extractor.policy_net, policy.action_net)


def discrepancy(means, target):
    """Per state, half squared Euclidean distance between raw action means."""
    return (means - target).square().sum(dim=1).mean() * .5


def fingerprint(module):
    h = hashlib.sha256()
    for key, param in sorted(module.state_dict().items()):
        h.update(key.encode())
        h.update(param.detach().numpy().tobytes())
    return h.hexdigest()


class Memory:
    def __init__(self, seed, weight, rolling=False):
        self.rng = np.random.default_rng([44023, seed])
        self.weight = weight
        self.rolling = rolling
        self.rows = []
        self.reads = 0
        self.draws = hashlib.sha256()
        self.teacher = None

    def capture(self, observations):
        x = observations.reshape(-1, 64).copy()
        assert x.shape == (BATCH, 64) and len(self.rows) < ROLLS
        assert (x[:, 18] == 1.).all() and (x[:, 20:] == 0.).all()
        self.rows.append(x)

    def seal(self, actor):
        assert self.teacher is None and len(self.rows) == ROLLS
        self.bank = torch.from_numpy(np.concatenate(self.rows))
        self.rows.clear()
        self.teacher = copy.deepcopy(actor).requires_grad_(False).eval()
        self.initial = fingerprint(self.teacher)
        self.states = hashlib.sha256(self.bank.numpy().tobytes()).hexdigest()

    @torch.no_grad()
    def draw(self, actor):
        """One matched tensor of supervision before any minibatch update."""
        idx = self.rng.integers(0, len(self.bank), size=(STEPS * REMIND,), dtype=np.int64)
        self.draws.update(idx.tobytes())
        states = self.bank.index_select(0, torch.from_numpy(idx))
        labeler = actor if self.rolling else self.teacher
        targets = labeler(states)
        self.reads += len(idx)
        return states.view(STEPS, REMIND, -1), targets.view(STEPS, REMIND, -1)


def model_kwargs(seed):
    settings = dict(n_steps=BATCH // STREAMS, batch_size=MINI, n_epochs=EPOCHS,
                    gamma=.993, gae_lambda=.965, clip_range=.2, ent_coef=0., vf_coef=.5,
                    max_grad_norm=.5, normalize_advantage=False, device="cpu", seed=seed,
                    use_sde=False)
    net = dict(net_arch=dict(pi=[64, 64], vf=[64, 64]), activation_fn=nn.Tanh,
               log_std_init=math.log(.50), optimizer_kwargs=dict(eps=1e-5))
    return settings, net


class Learner(sb.PPO):
    def configure(self, seed, order, arm, weight, out, writer, started):
        self.seed_id, self.order, self.arm = seed, order, arm
        self.out, self.writer, self.started = out, writer, started
        self.actor = actor_mean(self.policy)
        self.cache = Memory(seed, weight, arm == "recent")
        self.boundary = order.index("recover") * UPDATES
        # Review and Late save their last early standing states sooner. All auxiliary
        # computation starts after the identical total decision count.
        self.begin = 12 * UPDATES
        self.marks = {0: sha(out / "0.pt")}
        self.wall_aux = 0.

    def train(self):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        k = self.num_timesteps // BATCH
        buf = self.rollout_buffer
        cache = self.cache
        assert buf.full and np.isfinite(buf.returns).all()
        if self.boundary - ROLLS < k <= self.boundary:
            cache.capture(buf.observations)
        if k > self.begin:
            t = monotonic()
            states, targets = cache.draw(self.actor)
            self.wall_aux += monotonic() - t
        clip = self.clip_range(self._current_progress_remaining)
        assert clip == .2 and self.clip_range_vf is None and self.ent_coef == 0.
        assert self.target_kl is None and not self.normalize_advantage
        assert self.policy.optimizer.param_groups[0]["lr"] == rate(1 - k / (SLOTS * UPDATES))
        log = []
        for _ in range(self.n_epochs):
            for batch in buf.get(self.batch_size):
                values, lp, ent = self.policy.evaluate_actions(batch.observations, batch.actions)
                delta = lp - batch.old_log_prob
                ratio = delta.exp()
                adv = batch.advantages
                pg = -torch.min(adv * ratio, adv * ratio.clamp(1 - clip, 1 + clip)).mean()
                vf = nn.functional.mse_loss(batch.returns, values.flatten())
                loss = pg + self.ent_coef * (-ent.mean()) + self.vf_coef * vf
                drift = 0.
                if k > self.begin:
                    j = len(log)
                    anchor = discrepancy(self.actor(states[j]), targets[j])
                    # Zero weight still traverses the same autograd graph.
                    loss = loss + cache.weight * anchor
                    drift = anchor.item()
                with torch.no_grad():
                    kl = (ratio - 1 - delta).mean().item()
                    fraction = ((ratio - 1).abs() > clip).float().mean().item()
                self.policy.optimizer.zero_grad()
                loss.backward()
                norm = nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()
                log.append((pg.item(), vf.item(), drift, kl, fraction, norm.item()))
            self._n_updates += 1
        assert len(log) == STEPS and self._n_updates == k * EPOCHS and np.isfinite(log).all()
        if k == self.boundary:
            cache.seal(self.actor)
        slot = (k - 1) // UPDATES + 1
        measures = sum((e.stats for e in self.env.envs), Counter())
        for e in self.env.envs:
            e.stats.clear()
        self.writer.writerow([k, self.order[slot - 1], round(monotonic() - self.started, 3),
                              self.policy.optimizer.param_groups[0]["lr"], np.mean(buf.rewards),
                              np.mean(abs(buf.actions) > 1.), self.policy.log_std.exp().mean().item(),
                              measures["episodes"], measures["falls"], measures["hits"],
                              *np.mean(log, axis=0)])
        if k % UPDATES == 0:
            self.file.flush()
            if slot in self.save_at:
                path = self.out / f"{slot}.pt"
                torch.save(self.policy.state_dict(), path)
                self.marks[slot] = sha(path)
                print("saved", self.arm, self.seed_id, slot, self.order[slot - 1],
                      round(monotonic() - self.started, 1), flush=True)


def curriculum(arm, seed):
    kind = "revisit" if arm == "review" else "academy"
    order = timetable.schedule(kind, SLOTS, seed)
    marks = {3 * u for u in timetable.snapshots(kind)}
    if arm == "late":
        # Postpone unit 4 to the start of the final five-unit block. Preserve every
        # other lesson in its original relative order, including 64 race units.
        assert order[9:12] == ["stand"] * 3
        order = order[:9] + order[12:372] + order[9:12] + order[372:]
        marks.update([33, 81, 105, 153, 189, 369, 372])
    return order, marks


def train(job):
    root, arm, weight, seed, slots = job
    start, cpu = monotonic(), process_time()
    dest = root / f"{arm}-{seed}"
    dest.mkdir(parents=True, exist_ok=False)
    order, marks = curriculum(arm, seed)
    order = order[:slots]
    assert len(order) == slots and 12 < slots <= SLOTS
    settings, net = model_kwargs(seed)
    vec = DummyVecEnv([lambda i=i: Practice(order, seed, i, 2) for i in range(STREAMS)])
    # Keep the original full-career rate even if the pilot stops early.
    def lr(left):
        return rate(1 - round((1 - left) * slots * UPDATES) / (SLOTS * UPDATES))

    model = Learner("MlpPolicy", vec, learning_rate=lr, policy_kwargs=net, **settings)
    assert model.n_envs == STREAMS and not model.policy.squash_output
    assert model.device.type == "cpu" and model.policy.optimizer.defaults["eps"] == 1e-5
    assert all(getattr(model, k) == v for k, v in settings.items() if k not in ("clip_range", "device"))
    torch.save(model.policy.state_dict(), dest / "0.pt")
    meta = dict(seed=seed, arm=arm, weight=weight, order=order, settings=settings, xml=sha(WALK_XML),
                model=str(model.policy), torch=torch.__version__, sb3=sb.__version__,
                mujoco=mujoco.__version__, numpy=np.__version__, code=sha(Path(__file__)),
                academy={k: sha(HOME / k) for k in ["environment.py", "train.py", "timetable.py"]})
    (dest / "setup.json").write_text(json.dumps(meta, indent=2))
    with (dest / "progress.csv").open("x") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow("update skill seconds lr reward saturation std episodes falls hits "
                        "policy value anchor kl clip norm".split())
        model.file = fp
        model.save_at = marks | {slots, 60}
        model.configure(seed, order, arm, weight, dest, writer, start)
        model.learn(slots * SLOT)
    cache = model.cache
    assert model.num_timesteps == slots * SLOT and cache.initial == fingerprint(cache.teacher)
    assert cache.reads == (slots - 12) * UPDATES * STEPS * REMIND
    assert all(e.counter == slots * SLOT // STREAMS for e in vec.envs)
    exposure = sum(e.presented for e in vec.envs).tolist()
    assert exposure == [order.count(t) * SLOT for t in LESSONS]
    torch.save(cache.bank, dest / "states.pt")
    audit = dict(seconds=round(monotonic() - start, 3), cpu=round(process_time() - cpu, 3),
                 decision_counts=dict(zip(LESSONS, exposure)), optimizer_steps=slots * UPDATES * STEPS,
                 marks=model.marks, teacher=cache.initial, bank=cache.states, draws=cache.draws.hexdigest(),
                 reads=cache.reads, teacher_seconds=round(model.wall_aux, 3), log=sha(dest / "progress.csv"),
                 setup=sha(dest / "setup.json"))
    with (dest / "complete.json").open("x") as f:
        json.dump(audit, f, indent=2)
    vec.close()
    return arm, seed, audit["seconds"]


def run(dest, arms, seeds, slots, workers):
    jobs = [(dest, a, w, s, slots) for s in seeds for a, w in arms.items()]
    assert len(set(jobs)) == len(jobs) > 0
    assert not any((dest / f"{a}-{s}").exists() for _, a, _, s, _ in jobs)
    with get_context("fork").Pool(workers) as pool:
        for x in pool.imap_unordered(train, jobs):
            print("complete", *x, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("--pilot", action="store_true", required=True)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    run(a.dest, PILOT, PILOT_SEEDS, 60, a.workers)
