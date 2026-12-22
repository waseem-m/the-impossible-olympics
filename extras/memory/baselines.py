"""Matched Direct and Progressive PPO competitors. No changes to the five-arm trainer."""
import argparse
import csv
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic, process_time

import mujoco
import numpy as np
import stable_baselines3 as sb
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from academy import timetable
from academy.environment import HOME, LESSONS
from academy.train import BATCH, SLOT, STREAMS, Practice, sha
from memory import train
from memory.study import SEEDS, CURVE
from memory.train import UPDATES, STEPS, REMIND, SLOTS, rate, model_kwargs, actor_mean, fingerprint
from running import WALK_XML

ADDED = {"direct": "direct", "progressive": "ramp"}
AGES = tuple(sorted(set(CURVE) | set(range(0, 129, 8))))
HEADER = ("update skill seconds lr reward saturation std episodes falls hits "
          "policy value anchor kl clip norm").split()


def schedule(arm, seed):
    return timetable.schedule(ADDED[arm], SLOTS, seed)


class Placebo(train.Memory):
    """Discarded gradients from a matched number of observations of the actual task."""

    def capture(self, observations):
        x = observations.reshape(-1, 64).copy()
        assert x.shape == (BATCH, 64) and len(self.rows) < train.ROLLS
        assert (x[:, 18] == 0.).all() and np.isfinite(x).all()
        self.rows.append(x)


class Control(train.Learner):
    """Use the locked update verbatim. Neither baseline has a balance lesson."""

    def setup(self, seed, order, arm, out, log, started):
        self.seed_id, self.order, self.arm = seed, order, arm
        self.out, self.writer, self.started = out, csv.writer(log, lineterminator="\n"), started
        self.file = log
        self.writer.writerow(HEADER)
        self.actor = actor_mean(self.policy)
        self.cache = Placebo(seed, 0.)
        self.boundary = self.begin = 12*UPDATES
        self.marks = {0: sha(out / "0.pt")}
        self.save_at = {3*u for u in AGES}
        self.wall_aux = 0.


def fit(job):
    root, arm, seed, slots, padded = job
    assert arm in ADDED and 12 < slots <= SLOTS
    start, cpu = monotonic(), process_time()
    dest = root / f"{arm}-{seed}"
    dest.mkdir(parents=True, exist_ok=False)
    order = schedule(arm, seed)[:slots]
    vec = DummyVecEnv([lambda i=i: Practice(order, seed, i, 2) for i in range(STREAMS)])
    settings, net = model_kwargs(seed)

    def lr(left):
        return rate(1 - round((1 - left) * slots * UPDATES) / (SLOTS * UPDATES))

    model = (Control if padded else sb.PPO)("MlpPolicy", vec, learning_rate=lr, policy_kwargs=net, **settings)
    assert model.device.type == "cpu" and not model.policy.squash_output and model.n_envs == STREAMS
    assert model.policy.optimizer.defaults["eps"] == 1e-5 and model.clip_range(1.) == .2
    assert all(getattr(model, k) == v for k, v in settings.items() if k not in ("clip_range", "device"))
    torch.save(model.policy.state_dict(), dest / "0.pt")
    meta = dict(seed=seed, arm=arm, padded=padded, order=order, settings=settings,
                xml=sha(WALK_XML), model=str(model.policy), torch=torch.__version__,
                sb3=sb.__version__, mujoco=mujoco.__version__, numpy=np.__version__,
                code=sha(Path(__file__)), learner=sha(Path(train.__file__)),
                academy={k: sha(HOME / k) for k in ("environment.py", "train.py", "timetable.py")})
    (dest / "setup.json").write_text(json.dumps(meta, indent=2))
    with (dest / "progress.csv").open("x") as fp:
        if padded:
            model.setup(seed, order, arm, dest, fp, start)
            model.save_at.add(slots)
        model.learn(slots*SLOT)
    assert model.num_timesteps == slots*SLOT and model._n_updates == slots*UPDATES*train.EPOCHS
    counts = sum(e.presented for e in vec.envs).tolist()
    assert counts == [order.count(t)*SLOT for t in LESSONS]
    assert all(e.counter == slots*SLOT//STREAMS for e in vec.envs)
    audit = dict(seconds=round(monotonic()-start, 3), cpu=round(process_time()-cpu, 3),
                 decision_counts=dict(zip(LESSONS, counts)), optimizer_steps=slots*UPDATES*STEPS,
                 log=sha(dest / "progress.csv"), setup=sha(dest / "setup.json"))
    if padded:
        bank = model.cache
        assert bank.initial == fingerprint(bank.teacher)
        assert bank.reads == (slots-12)*UPDATES*STEPS*REMIND and bank.weight == 0.
        audit.update(marks=model.marks, teacher=bank.initial, bank=bank.states, draws=bank.draws.hexdigest(),
                     reads=bank.reads, teacher_seconds=round(model.wall_aux, 3))
    else:
        torch.save(model.policy.state_dict(), dest / f"{slots}.pt")
        audit.update(marks={n: sha(dest / f"{n}.pt") for n in (0, slots)})
    with (dest / "complete.json").open("x") as f:
        json.dump(audit, f, indent=2)
    vec.close()
    return arm, seed, audit["seconds"]


def receipt(root, arm, seed, slots=SLOTS):
    folder = root / f"{arm}-{seed}"
    audit = json.loads((folder / "complete.json").read_text())
    info = json.loads((folder / "setup.json").read_text())
    assert (info["seed"], info["arm"], info["padded"]) == (seed, arm, True)
    assert audit["setup"] == sha(folder / "setup.json") and audit["log"] == sha(folder / "progress.csv")
    assert info["settings"] == model_kwargs(seed)[0] and info["xml"] == sha(WALK_XML)
    assert info["code"] == sha(Path(__file__)) and info["learner"] == sha(Path(train.__file__))
    assert all(sha(HOME / k) == v for k, v in info["academy"].items())
    order = schedule(arm, seed)[:slots]
    assert info["order"] == order
    assert audit["decision_counts"] == {k: order.count(k)*SLOT for k in LESSONS}
    assert audit["optimizer_steps"] == slots*UPDATES*STEPS
    assert audit["reads"] == (slots-12)*UPDATES*STEPS*REMIND
    assert set(map(int, audit["marks"])) == {u*3 for u in AGES if u*3 <= slots} | {slots}
    for k, h in audit["marks"].items():
        assert sha(folder / (k+".pt")) == h
    with (folder / "progress.csv").open() as f:
        log = list(csv.DictReader(f))
    assert len(log) == slots*UPDATES
    for i, r in enumerate(log):
        assert (int(r["update"]), r["skill"]) == (i+1, order[i//UPDATES])
        assert float(r["lr"]) == rate(1-(i+1)/(SLOTS*UPDATES))
    return audit


def compare(root, pilot):
    data = []
    for a in ADDED:
        d = receipt(root / "padded", a, pilot, 13)
        folder = root / f"stock/{a}-{pilot}"
        b = json.loads((folder / "complete.json").read_text())
        assert b["decision_counts"] == d["decision_counts"]
        assert b["optimizer_steps"] == d["optimizer_steps"]
        for k in (0, 13):
            assert b["marks"][str(k)] == d["marks"][str(k)] == sha(folder / f"{k}.pt")
        data.append(dict(arm=a, seed=pilot, steps=13*SLOT, paired_fits=2, optimizer=d["optimizer_steps"],
                         first=d["marks"]["0"], last=d["marks"]["13"], draws=d["draws"],
                         padded_cpu=d["cpu"], stock_cpu=b["cpu"]))
    assert data[0]["first"] == data[1]["first"] and data[0]["draws"] == data[1]["draws"]
    assert data[0]["last"] != data[1]["last"]
    with (root / "check.json").open("x") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    assert set(args.seeds) <= set(SEEDS) and len(args.seeds) == len(set(args.seeds))
    if args.pilot:
        jobs = [(args.dest / kind, a, 4003, 13, kind=="padded")
                for a in ADDED for kind in ("padded", "stock")]
    else:
        jobs = [(args.dest, a, seed, SLOTS, True) for seed in args.seeds for a in ADDED]
    assert not any((dest / f"{a}-{s}").exists() for dest, a, s, *_ in jobs)
    with get_context("fork").Pool(args.workers) as pool:
        for item in pool.imap_unordered(fit, jobs):
            print("completed", *item, flush=True)
    if args.pilot:
        compare(args.dest, 4003)
