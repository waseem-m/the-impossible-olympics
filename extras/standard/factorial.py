"""Small, separate information × practice screen. No access to the final key set."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from time import process_time, monotonic
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import stable_baselines3 as sb
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from archive_store import bind, GIB
from academy.train import Practice, SLOT, STREAMS, BATCH
from academy.timetable import PREP
from .files import OUT, data, deps, dump, read, sha, table, weight
from . import catalog, courses, judging, priority, venue

deps()
from clinic import sight, visitors
from memory.train import model_kwargs, rate

SEEDS = (5201, 5202)
SCHEDULES = ("direct", "sequential")
MODES = ("original", "full")
CASES = tuple(product(SEEDS, SCHEDULES, MODES))
AGES = (0, 8, 16, 24, 32)
LOG = OUT / "pilot"
BULK = OUT / "factorial"


def sequence(name):
    if name == "direct":
        return ["race"] * 32
    assert name == "sequential"
    prep = [t for t, n in PREP for _ in range(n // 4)]
    assert len(prep) == 16 and all(n % 4 == 0 for _, n in PREP)
    return prep + ["race"] * 16


class Lane(Practice):
    def __init__(self, seed, arm, mode, lane):
        super().__init__(sequence(arm), seed, lane, 2)
        self.record = True
        self.mode = mode
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (477,), np.float32)
        self.zero = np.zeros(413, np.float32)

    def joined(self, x):
        extra = self.reader.readout.obs() if self.reader else self.zero
        return sight.combine(x, extra, self.mode)

    def reset(self, *, seed=None, options=None):
        x, _ = super().reset(seed=seed, options=options)
        if self.bars:
            # Same time base for every moving lesson, including virtual bars.
            assert self.limit == 1500
            reader = visitors.sensor(self, venue.config("cadence/long"), 12)
            self.reader = SimpleNamespace(body=self, readout=reader)
        else:
            self.reader = None
        return self.joined(x), {}

    def step(self, u):
        x, v, end, cut, info = super().step(u)
        if self.reader:
            sight.Senses.after_step(self.reader)
        return self.joined(x), v, end, cut, info


def fingerprint(policy):
    return sha256(b"".join(t.numpy().tobytes() for t in policy.state_dict().values())).hexdigest()


def extension(policy):
    return [getattr(policy.mlp_extractor, a)[0].weight[:, 64:] for a in ("policy_net", "value_net")]


def build(seed, arm, mode):
    settings, net = model_kwargs(seed)
    vec = DummyVecEnv([lambda k=k: Lane(seed, arm, mode, k) for k in range(STREAMS)])
    model = Pilot("MlpPolicy", vec, policy_kwargs=net, learning_rate=rate, **settings)
    # The optimizer holds the same tensor objects before and after the split.
    before = {id(p) for p in model.policy.parameters()}
    with torch.no_grad():
        for attr in ("policy_net", "value_net"):
            layers = getattr(model.policy.mlp_extractor, attr)
            layers[0] = sight.Ingress(layers[0])
    assert before == {id(p) for p in model.policy.parameters()}
    assert all(torch.count_nonzero(t) == 0 for t in extension(model.policy))
    assert model.n_envs == 16 and model.n_steps == 128 and model.batch_size == 256
    model.mode = mode
    return model, settings


class Pilot(sb.PPO):
    def train(self):
        b = self.rollout_buffer
        assert b.full and np.isfinite(b.returns).all()
        if self.mode == "original":
            assert not b.observations[:, :, 64:].any()
        initial = self.num_timesteps == BATCH
        if initial:
            self.first = sha256(
                b.actions.tobytes() + b.rewards.tobytes() + b.returns.tobytes()
            ).hexdigest()
        b_reward = b.rewards.mean()
        spread = self.policy.log_std.exp().mean().item()
        super().train()
        assert self._n_updates == self.num_timesteps // BATCH * 7
        if self.num_timesteps % SLOT == 0:
            k = self.num_timesteps // SLOT
            norms = [float(t.detach().norm()) for t in extension(self.policy)]
            if self.mode == "original":
                assert norms == [0, 0]
            self.log.append(
                dict(
                    slot=k,
                    skill=self.env.envs[0].order[k - 1],
                    lr=self.policy.optimizer.param_groups[0]["lr"],
                    last_rollout_reward=b_reward,
                    spread=spread,
                    extra_actor=norms[0],
                    extra_critic=norms[1],
                )
            )
            if k in AGES:
                record(self, k)


def record(model, k):
    f = model.output / f"{k}.pt"
    with f.open("xb") as fp:
        torch.save(model.policy.state_dict(), fp)
    model.checkpoints[str(k)] = sha(f)


def label(case):
    return "-".join(map(str, case))


def fit(case):
    priority.guard()
    seed, arm, mode = case
    f = LOG / label(case)
    if (f / "receipt.json").exists():
        return read(f / "receipt.json")
    f.mkdir(parents=True, exist_ok=False)
    wall, cpu = monotonic(), process_time()
    m, settings = build(*case)
    m.output = BULK / f.name
    m.output.mkdir(exist_ok=False)
    m.log = []
    m.checkpoints = {}
    before = fingerprint(m.policy)
    record(m, 0)
    m.learn(32 * SLOT)
    order = sequence(arm)
    assert m.num_timesteps == SLOT * 32 and all(x.counter == 32 * SLOT // 16 for x in m.env.envs)
    assert all(m.log[-1][k] > 0 for k in ("extra_actor", "extra_critic")) == (mode == "full")
    actual = int(next(iter(m.policy.optimizer.state.values()))["step"])
    assert actual == 28672
    m.env.close()
    table(f / "progress.csv", m.log)
    proof = dict(
        seed=seed,
        schedule=arm,
        mode=mode,
        settings=settings,
        order=order,
        code=sha(Path(__file__)),
        design=courses.verify(),
        initial=before,
        first=m.first,
        decisions=m.num_timesteps,
        optimizer=actual,
        marks=m.checkpoints,
        progress=sha(f / "progress.csv"),
        cpu=process_time() - cpu,
        wall=monotonic() - wall,
    )
    dump(f / "receipt.json", proof)
    return proof


def grade(case):
    priority.guard()
    seed, arm, mode = case
    d = LOG / label(case)
    doc = read(d / "receipt.json")
    assert doc["code"] == sha(Path(__file__)) and sha(d / "progress.csv") == doc["progress"]
    results = []
    for k in AGES:
        f = BULK / d.name / f"{k}.pt"
        assert sha(f) == doc["marks"][str(k)]
        view = "clinic:" + mode
        item = dict(view=view, **catalog.register(weight(f), view))
        for panel, key in courses.trials("pilot"):
            check = venue.witness(venue.reset(panel, key))
            r = judging.certified(item, panel, key, check=check, force=key == courses.BASE["pilot"])
            results.append(dict(seed=seed, schedule=arm, mode=mode, slot=k, **r))
    table(BULK / d.name / "scores.csv.gz", results)
    return len(results)


def summarize():
    combined = []
    summary = []
    for case in CASES:
        rows = data(BULK / label(case) / "scores.csv.gz")
        assert len(rows) == 48 * len(AGES)
        combined.extend(rows)
        for k in AGES:
            r = [v for v in rows if int(v["slot"]) == k]
            assert len(r) == 48
            seconds = [int(v["stop"]) * 0.002 for v in r if int(v["success"])]
            summary.append(
                dict(
                    seed=case[0],
                    schedule=case[1],
                    mode=case[2],
                    slot=k,
                    success=len(seconds),
                    rate=len(seconds) / 48,
                    prefix=sum(int(v["prefix"]) for v in r) / 48,
                    speed_mps=sum(24 / t for t in seconds) / len(seconds) if seconds else "",
                    metres=np.mean([float(v["metres"]) for v in r]),
                )
            )
    table(LOG / "aggregate.csv", summary)
    table(BULK / "all.csv.gz", combined)
    gate = {}
    for arm in SCHEDULES:
        deltas = []
        for s in SEEDS:
            a, b = [v for v in summary if v["slot"] == 32 and v["seed"] == s and v["schedule"] == arm]
            assert a["mode"] == "original" and b["mode"] == "full"
            deltas.append((b["rate"] - a["rate"], b["prefix"] - a["prefix"]))
        flag = all(x >= -0.1 for x, y in deltas) and (
            all(x >= 0.1 for x, y in deltas) or all(y >= 0.5 for x, y in deltas)
        )
        gate[arm] = dict(full_minus_masked=deltas, consider_expansion=flag)
    dump(LOG / "gate.json", gate)
    print(gate)


def audit():
    for seed in SEEDS:
        records = [read(LOG / label(case) / "receipt.json") for case in CASES if case[0] == seed]
        assert len(set(r["initial"] for r in records)) == 1
        for arm in SCHEDULES:
            a, b = [r for r in records if r["schedule"] == arm]
            assert all(a[k] == b[k] for k in ("order", "first", "settings", "decisions", "optimizer"))
    print("Eight completed matched fits", flush=True)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    assert 1 <= args.workers <= 8
    priority.guard()
    bind(BULK, expected=GIB // 3)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("fork")) as pool:
        for v in pool.map(fit, CASES):
            print(v["schedule"], v["seed"], v["mode"], v["decisions"], flush=True)
        audit()
        assert sum(pool.map(grade, CASES)) == len(CASES) * 48 * len(AGES)
    summarize()
