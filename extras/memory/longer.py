"""Isolated double-budget careers. Use only in processes dedicated to this experiment."""
import argparse
from contextlib import contextmanager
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
from academy.environment import EXAMS, HOME, LESSONS
from academy.train import Practice, SLOT, STREAMS, BATCH, sha
from memory import train, baselines
from memory.study import PROBE, EXAM, TOUR
from memory.train import UPDATES, STEPS, REMIND, rate, model_kwargs, fingerprint
from running import WALK_XML

WIDTH = 768
UNITS = WIDTH // 3
ALL = ("direct", "progressive", "plain", "extended", "coach", "extended-coach")
WAVES = ((4101, 4102, 4103, 4104), (4105, 4106))
COMMON = tuple(range(0, UNITS+1, 16))
MAJOR = (64, 128, 192, 256)
TEACH = ("coach", "extended-coach")
DOUBLE = ("extended", "extended-coach")
REGULAR = ("plain", "coach")


def blocks(arm):
    if arm == "direct":
        return ()
    if arm == "progressive":
        return (("low", 64), ("medium", 64))
    if arm not in REGULAR + DOUBLE:
        raise ValueError(arm)
    return tuple((task, count * (2 if arm in DOUBLE else 1)) for task, count in timetable.PREP)


def preparation(arm):
    return sum(k for _, k in blocks(arm))


def plan(arm):
    return timetable.blocks((t, n*3) for t,n in blocks(arm)) + ["race"] * (WIDTH - 3*preparation(arm))


def lessons(arm):
    start = 0
    out = []
    for subject, length in blocks(arm):
        out.append((subject, start + length//2, start + length))
        start += length
    return out


def tests(arm):
    """An age is measured in 98,304 decisions. Never use a partial age."""
    tests = {(3*u, "race"): (EXAM if u in MAJOR else PROBE) for u in COMMON}
    for skill, mid, end in lessons(arm):
        tests[3*mid, skill] = tests[3*end, skill] = PROBE
        tests.setdefault((3*end,"race"), PROBE)
    for skill in set(EXAMS[:-1]) | set(t for t,_ in blocks(arm)):
        tests[WIDTH, skill] = PROBE
    tests[WIDTH, "tour"] = TOUR
    return tests


def saves(arm):
    return {k for k,_ in tests(arm)} | {12, 24} | {3*u for u in baselines.AGES if u <= 64}


class Later(train.Memory):
    """At ages 4–8, zero-weight padding from the current rollout, then seal the real bank."""

    def __init__(self, seed, weight):
        super().__init__(seed, 0., rolling=True)
        self.effective = weight

    def seal(self, actor):
        super().seal(actor)
        self.weight, self.rolling = self.effective, False


class Student(train.Learner):
    def train(self):
        if self.begin < self.num_timesteps//BATCH <= self.boundary:
            assert isinstance(self.cache, Later) and self.cache.teacher is None
            assert self.cache.rolling and self.cache.weight == 0.
            # Preserve the regular 8,192-index stream. No data enter the lasting
            # bank except the four rollouts captured in Learner at lesson end.
            x = torch.from_numpy(self.rollout_buffer.observations.reshape(BATCH,64))
            self.cache.bank = x.repeat(train.ROLLS,1)
        super().train()


@contextmanager
def reference_calendar():
    """The frozen Learner reads SLOTS only to assert its expected learning rate.

    Bind that assertion to the longer horizon inside a dedicated child process.
    The rate itself is supplied to PPO below. No source or other worker changes.
    """
    old = train.SLOTS
    assert old == 384
    try:
        train.SLOTS = WIDTH
        yield
    finally:
        train.SLOTS = old


def one(job):
    root, arm, seed, slots, padded = job
    start, cpu = monotonic(), process_time()
    assert arm in ALL and 24 < slots <= WIDTH
    folder = root / f"{arm}-{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    order = plan(arm)[:slots]
    settings, net = model_kwargs(seed)
    weight = 30. if arm in TEACH else 0.
    vec = DummyVecEnv([lambda j=j: Practice(order,seed,j,2) for j in range(STREAMS)])

    def lr(left):
        return rate(1 - round((1-left)*slots*UPDATES)/(WIDTH*UPDATES))

    model = (Student if padded else sb.PPO)("MlpPolicy", vec, learning_rate=lr,
                                            policy_kwargs=net, **settings)
    assert all(getattr(model,k)==v for k,v in settings.items() if k not in ("clip_range","device"))
    assert model.policy.optimizer.defaults["eps"] == 1e-5 and model.device.type == "cpu"
    assert model.n_envs == STREAMS and not model.policy.squash_output and model.clip_range(1.) == .2
    torch.save(model.policy.state_dict(), folder / "0.pt")
    info = dict(arm=arm, seed=seed, padded=padded, weight=weight, order=order,
                settings=settings, model=str(model.policy), xml=sha(WALK_XML),
                torch=torch.__version__, mujoco=mujoco.__version__, sb3=sb.__version__,
                numpy=np.__version__, learner=sha(Path(train.__file__)), code=sha(Path(__file__)),
                baselines=sha(Path(baselines.__file__)),
                academy={k:sha(HOME/k) for k in ("environment.py","timetable.py","train.py")})
    (folder / "setup.json").write_text(json.dumps(info,indent=2)+"\n")
    with (folder / "progress.csv").open("x") as fp, reference_calendar():
        if padded:
            # Do not call configure() on the original five-arm schedules.
            model.arm, model.order, model.seed_id = arm, order, seed
            model.save_at = saves(arm) | {slots}
            model.writer, model.file = csv.writer(fp, lineterminator="\n"), fp
            model.writer.writerow(baselines.HEADER)
            model.out, model.started = folder, start
            model.marks = {0: sha(folder/"0.pt")}
            model.wall_aux = 0.
            model.actor = train.actor_mean(model.policy)
            model.boundary = (24 if arm in DOUBLE else 12)*UPDATES
            model.begin = 12*UPDATES
            factory = Later if arm in DOUBLE else (train.Memory if arm in REGULAR else baselines.Placebo)
            model.cache = factory(seed,weight)
        model.learn(slots*SLOT)
    assert model.num_timesteps == slots*SLOT and model._n_updates == slots*UPDATES*train.EPOCHS
    assert all(e.counter == slots*SLOT//STREAMS for e in vec.envs)
    actual = sum(e.presented for e in vec.envs).tolist()
    assert actual == [order.count(t)*SLOT for t in LESSONS]
    if padded:
        cache = model.cache
        assert cache.initial == fingerprint(cache.teacher) and not cache.rolling
        assert cache.weight == weight and cache.reads == (slots-12)*UPDATES*STEPS*REMIND
        torch.save(cache.bank,folder/"states.pt")
        bill = dict(marks=model.marks, teacher=cache.initial, bank=cache.states,
                    draws=cache.draws.hexdigest(), reads=cache.reads, teacher_seconds=model.wall_aux)
    else:
        torch.save(model.policy.state_dict(),folder/f"{slots}.pt")
        bill = dict(marks={k:sha(folder/f"{k}.pt") for k in (0,slots)})
    bill.update(seconds=round(monotonic()-start,3), cpu=round(process_time()-cpu,3),
                steps=slots*SLOT, counts=dict(zip(LESSONS,actual)), optimizer=slots*UPDATES*STEPS,
                setup=sha(folder/"setup.json"), log=sha(folder/"progress.csv"))
    (folder/"complete.json").write_text(json.dumps(bill,indent=2)+"\n")
    vec.close()
    return arm,seed,padded,bill["seconds"]


def smoke(root):
    rows = {}
    for name in ("plain","extended","extended-coach","stock"):
        lab = "extended" if name=="stock" else name
        path = root / ("stock" if name=="stock" else "padded") / f"{lab}-4004"
        bill = json.loads((path/"complete.json").read_text())
        assert bill["steps"] == 25*SLOT and bill["optimizer"] == 25*UPDATES*STEPS
        for s, mark in bill["marks"].items():
            assert mark == sha(path/(s+".pt"))
        rows[name] = bill
    assert len({r["marks"]["0"] for r in rows.values()}) == 1
    left, right = rows["extended"],rows["extended-coach"]
    assert left["marks"]["25"] == rows["stock"]["marks"]["25"] != right["marks"]["25"]
    assert all(left["marks"][str(k)] == right["marks"][str(k)] for k in (12,24))
    assert all(left[x] == right[x] for x in ("teacher","bank","reads","draws"))
    assert rows["plain"]["marks"]["12"] == left["marks"]["12"]
    assert rows["plain"]["draws"] == left["draws"]
    checks = {n:{k:r[k] for k in ("marks","steps","optimizer","counts","cpu")} for n,r in rows.items()}
    with (root/"parity.json").open("x") as out:
        json.dump(checks,out,indent=2)
        out.write("\n")
    print("Stock and padded match, coach diverges on schedule")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest",type=Path)
    p.add_argument("part",choices=("check","first","second"))
    p.add_argument("--workers",type=int,default=12)
    a = p.parse_args()
    if a.part=="check":
        jobs = [(a.dest/"padded",arm,4004,25,True) for arm in ("plain","extended","extended-coach")]
        jobs.append((a.dest/"stock","extended",4004,25,False))
    else:
        seeds = WAVES[int(a.part=="second")]
        jobs = [(a.dest,arm,s,WIDTH,True) for s in seeds for arm in ALL]
    assert not any((path/f"{arm}-{seed}").exists() for path,arm,seed,*_ in jobs)
    with get_context("fork").Pool(min(len(jobs),a.workers)) as pool:
        for ans in pool.imap_unordered(one,jobs):
            print("done",*ans,flush=True)
    if a.part=="check":
        smoke(a.dest)
