"""An unchanged historical PPO fit with an observer for the missing Adam state.

New careers stop at the exact inherited updates without shortening annealing.
No mutation of the original trainer, its module globals or any source checkout.
"""

import argparse
from copy import copy
from multiprocessing import get_context
import os
from pathlib import Path
from time import process_time, monotonic
from types import FunctionType, SimpleNamespace

import stable_baselines3 as sb
import torch
from archive_store import bind, GIB
from . import priority
from .files import CHAIN, HERE, LATE, OUT, SOURCE, deps, dump, read, sha, weight

deps()
import practice

CAREERS = tuple(range(6201, 6207))
ROOT = OUT / "phase-logs"
BULK = OUT / "replications"
SCHEDULE = sha(HERE / "HISTORIES.md")
torch.set_num_threads(1)


def publish_policy(file, state):
    path = BULK / file.relative_to(ROOT)
    path.parent.mkdir(parents=True, exist_ok=True)
    assert not os.path.lexists(file)
    # Use path mode for stable PyTorch archive basenames. Don't write through
    # a Linux temporary file or create a cross-device hard link.
    if os.path.lexists(path):
        raise FileExistsError(path)
    torch.save(state, path)
    file.symlink_to(path)
    assert file.samefile(path)


class Saving:
    def __getattr__(self, name):
        return getattr(torch, name)

    def save(self, state, file):
        publish_policy(file, state)


def capture(folder, lab, recipe, stop, adam):
    total = recipe["rounds"]
    size = recipe.get("size", 2048)
    captured = {}

    class Watch(sb.PPO):
        def collect_rollouts(self, *args, **kwargs):
            if self.num_timesteps == stop * size:
                assert stop < total
                assert (folder / lab / f"{stop}.pt").is_file()
                return False
            return super().collect_rollouts(*args, **kwargs)

        def train(self):
            super().train()
            if self.num_timesteps == stop * size:
                assert self._n_updates == stop * self.n_epochs
                steps = stop * size * self.n_epochs // self.batch_size
                assert all(int(t["step"]) == steps for t in self.policy.optimizer.state.values())
                captured.update(steps=self.num_timesteps, updates=self._n_updates, optimizer_steps=steps)
                if adam:
                    publish_policy(
                        folder / lab / "adam.pt",
                        dict(optimizer=self.policy.optimizer.state_dict(), **captured),
                    )

    def note(path, obj):
        # The historical final receipt assumes the last checkpoint has
        # the nominal length. A truncated phase gets our own receipt below.
        if path.name != "done.json" or stop == total:
            practice.save(path, obj)

    def safe_sha(path):
        if stop < total and Path(path) == folder / lab / f"{total}.pt":
            return None
        return practice.sha(path)

    src = practice.train
    scope = dict(
        src.__globals__,
        sb=SimpleNamespace(PPO=Watch, __version__=sb.__version__),
        torch=Saving(),
        save=note,
        sha=safe_sha,
    )
    fit = FunctionType(src.__code__, scope, src.__name__, src.__defaults__, src.__closure__)
    fit.__kwdefaults__ = copy(src.__kwdefaults__)
    assert stop == total or stop % recipe.get("interval", 128) == 0
    fit((lab, recipe), archive=folder)
    assert captured["steps"] == stop * size
    return captured


def phase(tag, index):
    priority.guard()
    bind(BULK, expected=GIB // 5)
    assert tag in ("historical", *CAREERS)
    recovered = tag == "historical"
    assert not recovered or index == len(CHAIN) - 1
    name, k = CHAIN[index]
    recipe = read(SOURCE / name / "config.json")["cfg"]
    parent = None
    if recovered:
        parent = SOURCE / "horizon/fast/128.pt"
    else:
        recipe["seed"] = 10 * tag + index
        if index:
            prev, mark = CHAIN[index - 1]
            parent = ready(tag, index - 1) / f"{mark}.pt"
    if parent is not None:
        # Use the absolute *Linux* path to retain the same interpretation under mirroring.
        recipe["init"] = str(parent)
    else:
        assert not recipe.get("init")
    prior = sha(parent) if parent else ""
    record = ROOT / str(tag) / f"phase-{index}.json"
    if record.exists():
        done = read(record)
        assert done["parent"] == prior and done["recipe"] == recipe and done["plan"] == SCHEDULE
        return ready(tag, index)
    # Preserve incomplete attempts. Exactly one recovery attempt per phase.
    retry = 0
    while (ROOT / str(tag) / str(retry) / name).exists():
        retry += 1
    if retry > 1:
        raise RuntimeError(f"Two attempts already made for {tag}/{name}")
    folder = ROOT / str(tag) / str(retry)
    start, cpu = monotonic(), process_time()
    counts = capture(folder, name, recipe, k, recovered)
    stage = folder / name
    from .files import data

    log = data(stage / "progress.csv")
    assert len(log) == k and int(log[-1]["steps"]) == counts["steps"]
    if recovered:
        old = SOURCE / name
        assert all(
            sha(old / p) == sha(stage / p)
            for p in ["first.json", *(f"{t}.pt" for t in range(0, 1793, 128))]
        )
        for a, b in zip(data(old / "progress.csv"), log, strict=True):
            del a["wall"], b["wall"]
            assert a == b
        saved = weight(stage / "adam.pt")
        assert saved["optimizer_steps"] == counts["optimizer_steps"] == 86016
    opts = read(stage / "config.json")
    assert (opts["parent"] or "") == prior
    dump(
        record,
        dict(
            tag=tag,
            stage=name,
            parent=prior,
            source=sha(SOURCE / name / "config.json"),
            code=sha(Path(__file__)),
            trainer=sha(Path(practice.__file__)),
            plan=SCHEDULE,
            stop=k,
            attempt=retry,
            **counts,
            recipe=recipe,
            wall=monotonic() - start,
            cpu=process_time() - cpu,
            log=sha(stage / "progress.csv"),
            checkpoints={p.name: sha(p) for p in sorted(stage.glob("*.pt"))},
        ),
    )
    return ready(tag, index)


def ready(tag, index=5):
    doc = read(ROOT / str(tag) / f"phase-{index}.json")
    path = ROOT / str(tag) / str(doc["attempt"]) / doc["stage"]
    assert (doc["stage"], doc["stop"]) == CHAIN[index]
    assert doc["log"] == sha(path / "progress.csv") and doc["plan"] == SCHEDULE
    for p, h in doc["checkpoints"].items():
        assert sha(path / p) == h
    return path


def career(s):
    for j in range(len(CHAIN)):
        phase(s, j)
    assert sum(read(ROOT / str(s) / f"phase-{i}.json")["steps"] for i in range(6)) == LATE
    return s


def admit():
    priority.guard((16, 16))
    assert bind(BULK, expected=GIB) == BULK
    assert (OUT / "handoff/release.exit").read_text().strip() == "0"
    assert len(read(OUT / "historical/roots.json")["eligible"]) < 6
    assert (OUT / "handoff/long.exit").read_text().strip() == "0"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=("adam", "careers"))
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    if a.job == "adam":
        phase("historical", 5)
    else:
        admit()
        assert 1 <= a.workers <= 6
        with get_context("fork").Pool(a.workers) as pool:
            for label in pool.imap_unordered(career, CAREERS):
                print("All stages complete", label, flush=True)
