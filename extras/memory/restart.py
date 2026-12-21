"""Teacher-free learning transfer. Match the optimizer, critic and action draws."""
import argparse
import hashlib
import json
import math
from multiprocessing import get_context
from pathlib import Path
from time import monotonic, process_time

import numpy as np
import stable_baselines3 as sb
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from academy.analysis import save
from academy.exam import trial
from academy.train import Practice, SLOT, STREAMS, BATCH, sha
from academy.transfer import transplant, SCALE
from memory.study import SEEDS, RESTART, ARMS
from memory.train import model_kwargs, EPOCHS

SOURCE = 192
STAGES = (0, 16, 32, 48)
CAST = (*ARMS, "fresh")


def origin(root, seed, arm):
    src = root / f"{'plain' if arm == 'fresh' else arm}-{seed}"
    slot = 0 if arm == "fresh" else SOURCE
    meta = json.loads((src / "setup.json").read_text())
    assert meta["seed"] == seed and len(meta["order"]) == 384
    path = src / f"{slot}.pt"
    if (src / "complete.json").exists():
        receipts = json.loads((src / "complete.json").read_text())
        assert sha(src / "setup.json") == receipts["setup"]
        assert sha(path) == receipts["marks"][str(slot)]
    return path, slot, meta["order"][:slot].count("race")


def fit(job):
    root, dest, seed, arm, stages = job
    path, slot, races = origin(root, seed, arm)
    run = dest / f"{arm}-{seed}"
    run.mkdir(parents=True, exist_ok=False)
    started, cpu = monotonic(), process_time()
    target = stages[-1]
    new = 790000 + seed
    env = DummyVecEnv([lambda i=i: Practice(["race"] * target, new, i, 2) for i in range(STREAMS)])
    settings, net = model_kwargs(new)
    net["log_std_init"] = math.log(SCALE)

    class Capture(sb.PPO):
        def train(self):
            assert np.isfinite(self.rollout_buffer.returns).all()
            super().train()
            assert self._n_updates == self.num_timesteps // BATCH * EPOCHS
            if self.num_timesteps % SLOT == 0 and self.num_timesteps // SLOT in stages:
                torch.save(self.policy.state_dict(), run / f"{self.num_timesteps // SLOT}.pt")

    model = Capture("MlpPolicy", env, policy_kwargs=net, learning_rate=.00022, **settings)
    other, mean = transplant(model, path)
    rng = hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
    torch.save(model.policy.state_dict(), run / "0.pt")
    model.learn(target * SLOT)
    assert all(e.counter == target * SLOT // STREAMS for e in env.envs)
    assert model.num_timesteps == target * SLOT
    env.close()
    record = dict(arm=arm, seed=seed, prep=slot * SLOT, previous_race=races * SLOT,
                  extra=target * SLOT, seconds=round(monotonic() - started, 3),
                  cpu=round(process_time() - cpu, 3), source=sha(path), code=sha(Path(__file__)),
                  settings=settings, other=other, mean=mean, rng=rng,
                  marks={s: sha(run / f"{s}.pt") for s in stages})
    with (run / "complete.json").open("x") as f:
        json.dump(record, f, indent=2)
    return arm, seed, record["seconds"]


def examine(job):
    path, seed, arm, st, key = job
    row, _, _ = trial(path, "race", key)
    return dict(seed=seed, arm=arm, slot=st, **row)


def audit(root, dest, seed, stages=STAGES, keys=RESTART):
    records, trials = [], []
    for arm in CAST:
        run = dest / f"{arm}-{seed}"
        record = json.loads((run / "complete.json").read_text())
        src, slot, races = origin(root, seed, arm)
        assert record["source"] == sha(src) and record["code"] == sha(Path(__file__))
        assert (record["seed"], record["arm"], record["extra"]) == (seed, arm, stages[-1] * SLOT)
        assert (record["prep"], record["previous_race"]) == (slot * SLOT, races * SLOT)
        for s in stages:
            file = run / f"{s}.pt"
            assert record["marks"][str(s)] == sha(file)
            trials.extend((file, seed, arm, s, key) for key in keys)
        a, _, ea = trial(src, "race", keys[0])
        q = ea.trace[:a["stop"]+1].copy()
        b, _, eb = trial(run / "0.pt", "race", keys[0])
        assert a == b
        np.testing.assert_array_equal(q, eb.trace[:b["stop"]+1])
        records.append(record)
    assert len({r["other"] for r in records}) == len({r["rng"] for r in records}) == 1
    return records, trials


def execute(operation, root, dest, seeds, workers):
    assert set(seeds) <= set(SEEDS) and len(set(seeds)) == len(seeds)
    with get_context("fork").Pool(workers) as pool:
        if operation == "train":
            jobs = [(root, dest, s, a, STAGES) for s in seeds for a in CAST]
            assert all(not (dest / f"{a}-{s}").exists() for s in seeds for a in CAST)
            for result in pool.imap_unordered(fit, jobs):
                print("restarted", *result, flush=True)
        else:
            for s in seeds:
                records, jobs = audit(root, dest, s)
                rows = list(pool.imap(examine, jobs, chunksize=6))
                save(dest / f"{s}.csv", rows)
                print("checked", s, len(records), len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("operation", choices=("train", "grade"))
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    execute(a.operation, a.root, a.dest, a.seeds, a.workers)
