"""Matched motor continuations. A committed layout uses only the actual current approach."""
import argparse
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import monotonic

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from tier1.common import (EXTRAS, HERE, historical, root, read, save, sha, stamp, store_state,
                          write_csv, of_state, versions)
from tier1.calibrate import selected
from tier1.obstacles import Track, card, source_actor, courses, ordinary, BARS
from tier1.rivals import Selector, group, living, opponent

PRACTICE = ("ordinary", "randomized", "adversarial")
RECOVERY = ("ppo", "kl", "copy")
PUPILS = (75201, 75202, 75203, 75204)
MOTOR = tuple(v+10000 for b in ("cat", "biped") for v in group(b))+PUPILS
SETTINGS = dict(n_steps=256, batch_size=512, n_epochs=6, gamma=1., learning_rate=.00002,
                gae_lambda=.995, clip_range=.16, ent_coef=0., vf_coef=.5, max_grad_norm=.5,
                normalize_advantage=True, use_sde=False, target_kl=None, clip_range_vf=None,
                device="cpu")


def practice_id(seed, lane, episode):
    assert 0 <= episode < 65536 and 0 <= lane < 8
    a, b = map(int, np.random.SeedSequence([20261223, seed, lane]).generate_state(2))
    index = ((a | 1)*episode+b) % 65536
    return 200000001 + (8*MOTOR.index(seed)+lane)*65536 + index


def sd1():
    return read(root()/"sd1/screen/decision.json")["selected"]


def recovery_source(row):
    d = HERE/"parents/sd1"
    if not d.exists():
        d = historical()/"extras/results"/row["trial"]
    assert sha(d/"config.json") == row["config"]
    cfg = read(d/"config.json")["cfg"]
    early, late = [d/(str(row[k]["age"])+".pt") for k in ("early", "late")]
    assert sha(early) == row["early"]["hash"] and sha(late) == row["late"]["hash"]
    return cfg, early, late


def folder(body, arm, seed):
    parent = root()/"sd1" if arm in RECOVERY else living(body)
    return parent/"motor"/f"{seed}-{arm}"


class Lesson(gym.Env):
    def __init__(self, body, cfg, seed, lane, arm, *, choices=None, rival=None):
        self.body, self.source, self.lane, self.arm = body, seed, lane, arm
        self.choices, self.rival = choices, rival
        self.space = Track(body, cfg)
        self.n = BARS[body]
        self.commands = self.replayed = self.episodes = self.commits = 0
        self.executed = np.zeros(6, int)
        self.finished = []
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (73 if body == "cat" else 413,), np.float32)
        self.action_space = gym.spaces.Box(-1., 1., (6,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.id = practice_id(self.source, self.lane, self.episodes)
        self.key = self.id-200000001+91000000 if self.body == "cat" else self.id
        self.episodes += 1
        self.prefix = []
        self.executed_actions = []
        self.order = -1
        if self.arm in ("randomized", "adversarial"):
            self.order = (int(np.random.default_rng([5642, self.id]).integers(6))
                          if self.arm == "randomized" else 0)
            plan = self.choices[self.order]
        else:
            plan = ordinary(self.body, self.key)
        self.pending = self.arm == "adversarial"
        return self.space.begin(self.key, plan), {}

    def commit(self):
        # Recompile fixed collision boxes. The cached commands are replayed exactly;
        # changing a triangulated collision tree in-place would invalidate the broad phase.
        lane = self.space
        previous = lane.entry
        self.order = int(self.rival(previous[2]))
        if self.order:
            lane.begin(self.key, self.choices[self.order])
            for action in self.prefix:
                lane.advance(action)
            self.replayed += len(self.prefix)
            assert lane.entry is not None and previous[3] == lane.entry[3]
        self.commits += 1
        self.pending = False

    def step(self, action):
        if hasattr(self,"executed_actions"):
            self.executed_actions.append(action.copy())
        self.commands += 1
        if self.pending:
            self.prefix.append(action.copy())
        track = self.space
        track.advance(action)
        if self.pending and track.entry is not None:
            self.commit()
        if not track.e.stop:
            return track.o, 0., False, False, {}
        grade = track.verdict()
        if self.order >= 0:
            self.executed[self.order] += 1
        self.finished.append(dict(lane=self.lane, episode=self.episodes, long_id=self.id, key=self.key,
                                  order=self.order, **grade))
        return track.o, grade["legal"]+grade["prefix"]/self.n, True, False, {}


def distillation_step(model, guide, method):
    """Actor objective from teacher.proximal on the student's new rollouts. No ratio teacher."""
    from teacher.proximal import forward_kl
    p = model.policy
    p.set_training_mode(True)
    model._update_learning_rate(p.optimizer)
    eps = model.clip_range(model._current_progress_remaining)
    w_pg, w_kl = {"ppo": (1., 0.), "kl": (1., .5), "copy": (0., 1.)}[method]
    data = []
    for _ in range(model.n_epochs):
        for batch in model.rollout_buffer.get(model.batch_size):
            x = batch.observations
            value, lp, _ = p.evaluate_actions(x, batch.actions)
            delta = lp-batch.old_log_prob
            ratio = delta.exp()
            a = batch.advantages
            a = (a-a.mean())/(a.std()+1e-8)
            surrogate = -torch.minimum(a*ratio, a*ratio.clamp(1.-eps, 1.+eps)).mean()
            kl = forward_kl(guide, p.action_dist.distribution.loc, x, p.log_std).mean()
            critic = torch.nn.functional.mse_loss(value.flatten(), batch.returns)
            loss = w_pg*surrogate+w_kl*kl+model.vf_coef*critic
            p.optimizer.zero_grad()
            loss.backward()
            n = torch.nn.utils.clip_grad_norm_(p.parameters(), model.max_grad_norm)
            p.optimizer.step()
            data.append([a.item() for a in (critic, surrogate, kl, n, (ratio-1-delta).mean())])
        model._n_updates += 1
    assert len(data) == 24
    return dict(zip(("value_loss", "policy_gradient_loss", "teacher_kl", "norm", "approx_kl"),
                    map(float, np.mean(data, axis=0))))


def train(body, arm, seed):
    recover = arm in RECOVERY
    rival = teacher = choices = None
    if recover:
        assert body == "cat" and seed in PUPILS
        row = sd1()
        if row is None:
            return
        cfg, early, entrant = recovery_source(row)
        teacher = torch.load(early, weights_only=True)
        rounds, actual = 16, seed
    else:
        assert arm in PRACTICE and seed in group(body)
        choice = selected(body)
        if choice is None:
            return
        cfg, entrant = card(choice["parent"])["cfg"], source_actor(choice["parent"])
        choices = courses(body, choice["index"])
        if arm == "adversarial":
            rival = Selector(opponent(body, seed, "layout"))
        rounds, actual = 48, seed+10000
    d = folder(body, arm, seed)
    if (d/"done.json").exists():
        return
    started = monotonic()
    d.mkdir(parents=True, exist_ok=True)
    env = DummyVecEnv([lambda i=i: Lesson(body, cfg, actual, i, arm, choices=choices, rival=rival)
                       for i in range(8)])
    progress = []
    update_s = 0.

    class Student(PPO):
        def train(self):
            nonlocal update_s
            t = monotonic()
            i = self.num_timesteps//2048
            b = self.rollout_buffer
            assert np.isfinite(b.returns).all()
            stream = sha256(b.actions.tobytes()+b.observations.tobytes()+b.rewards.tobytes()).hexdigest()
            if recover:
                metrics = distillation_step(self, teacher, arm)
            else:
                super().train()
                metrics = {k: float(self.logger.name_to_value["train/"+k])
                           for k in ("policy_gradient_loss", "value_loss", "approx_kl", "clip_fraction")}
            update_s += monotonic()-t
            assert np.isfinite(list(metrics.values())).all()
            progress.append(dict(epoch=i, stream=stream, reward=float(b.rewards.sum()),
                                 episodes=sum(len(e.finished) for e in env.envs),
                                 seconds=monotonic()-started, optimizer_s=update_s, **metrics))
            if i % 8 == 0:
                print(stamp(), body, arm, seed, i, f"{monotonic()-started:.2f}", flush=True)
                f = d/f"update-{i}.pt"
                if f.exists():
                    assert of_state(torch.load(f, weights_only=True)) == of_state(self.policy.state_dict())
                else:
                    store_state(f, self.policy.state_dict())

    model = Student("MlpPolicy", env, seed=actual, **SETTINGS)
    p = model.policy
    state = torch.load(entrant, weights_only=True)
    p.load_state_dict(state, strict=True)
    with torch.no_grad():
        p.value_net.weight.zero_()
        p.value_net.bias.zero_()
    init = of_state(p.state_dict())
    assert p.optimizer.state == {} and model.clip_range(.5) == .16
    assert all(getattr(model, k) == v for k, v in SETTINGS.items()
               if k not in ("device", "clip_range"))
    from correction.continuity import learn
    def resume_clock(elapsed,spent):
        nonlocal started,update_s
        started-=elapsed
        update_s=spent
    learn(model,rounds*2048,d,progress,resume_clock)
    assert model.num_timesteps == sum(e.commands for e in env.envs) == rounds*2048
    assert model._n_updates == 6*rounds
    steps = int(next(iter(p.optimizer.state.values()))["step"].item())
    assert steps == 24*rounds
    ledger = [r for e in env.envs for r in e.finished]
    write_csv(d/"episodes.csv", ledger)
    save(d/"progress.json", progress)
    result = dict(body=body, method=arm, seed=actual, parent=sha(entrant), settings=SETTINGS,
                  actor=sha(d/f"update-{rounds}.pt"), age=rounds, steps=steps,
                  prior=sha(early) if recover else None, version=versions(), start=init,
                  teacher=sha(opponent(body, seed, "layout")/"policy.pt") if rival else None,
                  stream=progress[0]["stream"], progress=sha(d/"progress.json"), source=sha(__file__),
                  decisions=model.num_timesteps, episodes=len(ledger), log=sha(d/"episodes.csv"),
                  prefix_replays=sum(e.replayed for e in env.envs), commits=sum(e.commits for e in env.envs),
                  layouts=sum(e.executed for e in env.envs).tolist(), optimizer_s=update_s,
                  seconds=monotonic()-started, protocol=sha(HERE/"HURDLES.md"), finished=stamp())
    save(d/"done.json", result)
    env.close()


def trained(body, arm, seed):
    d = folder(body, arm, seed)
    result = read(d/"done.json")
    fp = d/f"update-{result['age']}.pt"
    assert sha(fp) == result["actor"] and result["method"] == arm
    return fp


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("body", choices=("cat", "biped"))
    p.add_argument("arm", choices=(*PRACTICE, *RECOVERY))
    p.add_argument("seed", type=int)
    a = p.parse_args()
    train(a.body, a.arm, a.seed)
