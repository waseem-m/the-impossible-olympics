"""Two unpadded pilot replays using the vendored SB3 learner as shipped."""
from argparse import ArgumentParser
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic, process_time

import stable_baselines3 as sb
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from academy.train import SLOT, STREAMS, Practice, sha
from memory.train import PILOT_SEEDS, curriculum, model_kwargs, rate


def repeat(job):
    root, seed = job
    start, cpu = monotonic(), process_time()
    target = root / f"stock-{seed}"
    target.mkdir(parents=True, exist_ok=False)
    order = curriculum("plain", seed)[0][:60]
    env = DummyVecEnv([lambda i=i: Practice(order, seed, i, 2) for i in range(STREAMS)])
    cfg, net = model_kwargs(seed)
    model = sb.PPO("MlpPolicy", env, learning_rate=rate(1.), policy_kwargs=net, **cfg)
    model.learn(len(order) * SLOT)
    assert model.num_timesteps == 60 * SLOT and model._n_updates == 960 * 7
    torch.save(model.policy.state_dict(), target / "60.pt")
    evidence = dict(seed=seed, decisions=model.num_timesteps, sb3=sb.__version__,
                    seconds=round(monotonic()-start, 3), cpu=round(process_time()-cpu, 3),
                    final=sha(target / "60.pt"))
    with (target / "complete.json").open("x") as f:
        json.dump(evidence, f, indent=2)
    env.close()
    return evidence


def check(root, padded):
    records = []
    for seed in PILOT_SEEDS:
        name = root / f"stock-{seed}"
        a = json.loads((name / "complete.json").read_text())
        b = json.loads((padded / f"plain-{seed}" / "complete.json").read_text())
        assert a["seed"] == seed and a["decisions"] == sum(b["decision_counts"].values())
        assert a["final"] == sha(name / "60.pt") == b["marks"]["60"]
        records.append(dict(**a, matched_cpu=b["cpu"], matched_seconds=b["seconds"]))
    return records


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--check", type=Path, help="Existing matched pilot directory")
    a = p.parse_args()
    if a.check:
        print(json.dumps(check(a.out, a.check), indent=2))
    else:
        with get_context("fork").Pool(2) as pool:
            for evidence in pool.map(repeat, [(a.out, seed) for seed in PILOT_SEEDS]):
                print(evidence, flush=True)
