"""Arm C. Change only the reward relative to T1. Leave arm B's pinned source intact."""
import argparse
import fcntl
from pathlib import Path
import time

import torch

from archive_store import artifacts, capacity
from tier1 import train
from tier1.common import EXTRAS, HOME, of_state, read, save, sha, source, stamp
from tier1.sprint import panel
from earth_dx.experiment import (BLOCK, DECISIONS, FIRST, KEYS, MEASURE, ROUNDS,
                                 Boundary, Displacement, block, origin, verify)

NAME = "earth-dx099-v1"
SEEDS = tuple(range(86201, 86206))


def specification(seed):
    spec = origin(seed)
    spec.update(study=NAME, setup=train.settings("biped", seed))
    assert spec["setup"]["gamma"] == .99
    spec["implementation"].update(source("earth_dx/discount.py"))
    return spec


def advance(folder, seed, start, end, interval=BLOCK):
    """Use the same window boundaries as the registered undiscounted careers."""
    assert seed in SEEDS and 0 <= start < end <= ROUNDS
    assert start % interval == end % interval == 0 and interval % train.SPANS["biped"] == 0
    spec = specification(seed)
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "origin.json").exists():
        assert start == 0
        save(folder / "origin.json", spec)
    assert read(folder / "origin.json") == spec
    m = train.initial("biped", "T1", seed, first=start // train.SPANS["biped"])
    assert m.gamma == m.rollout_buffer.gamma == spec["setup"]["gamma"]
    m.env.envs = [Displacement(e) for e in m.env.envs]
    m.origin, m.path, m.rounds, m.logs = spec, folder, ROUNDS, []
    m.ages = m.save_at = set(range(interval, ROUNDS + 1, interval))
    init = of_state(m.policy.state_dict())
    m.audit = dict(poses="", worlds="", first="", falls=0, slots=0, switches=0,
                   used=[0]*4, unbroken=[0]*4, starts=[[0]*9 for _ in range(3)],
                   early=0, elapsed_s=0., optimizer_s=0.)
    if start:
        previous = verify(folder, start)
        state = torch.load(block(folder, start) / "resume.pt", weights_only=True)
        assert state["step"] == start and state["updates"] == start * m.n_epochs
        assert state["totals"] == previous["totals"]
        train.restore(m, state)
    persist = m.persist

    def commit(i):
        persist(i)
        if i == end and i < ROUNDS:
            raise Boundary

    m.persist = commit
    m.before, m.started = m.audit["elapsed_s"], time.monotonic()
    try:
        m.learn((ROUNDS - start) * DECISIONS, log_interval=None, reset_num_timesteps=False)
    except Boundary:
        pass
    finally:
        m.env.close()
        del m.persist
    assert m.num_timesteps == end * DECISIONS
    verify(folder, end)
    return init


def run(seed):
    root = artifacts(NAME, expected=1 << 29)
    artifacts("tier1-v1").mkdir(exist_ok=True)
    folder = root / str(seed)
    other = artifacts("earth-dx-v1") / str(seed)
    assert read(other / "origin.json") == origin(seed)
    spec = specification(seed)
    if (folder / "origin.json").exists():
        assert read(folder / "origin.json") == spec
    for i in range(BLOCK, ROUNDS + 1, BLOCK):
        path = block(folder, i)
        if not (path / "complete.json").exists():
            capacity(HOME)
            assert not any((block(folder, j) / "complete.json").exists()
                           for j in range(i+BLOCK, ROUNDS+1, BLOCK))
            init = advance(folder, seed, i-BLOCK, i)
            if seed in FIRST:
                assert init == read(other.parent/"controls"/str(seed)/"manifest.json")["init"]
        record = verify(folder, i)
        if i in MEASURE:
            key = dict(seed=seed, age=i, arm="dx99", actor=record["files"]["policy.pt"],
                       protocol=spec)
            output = path / "earth.json"
            if not output.exists():
                t = time.monotonic()
                races = panel("biped", path/"policy.pt", KEYS, events=("earth",))
                save(output, dict(identity=key, races=races, elapsed_s=time.monotonic()-t,
                                  finished=stamp()))
            data = read(output)
            assert data["identity"] == key
            assert [r["key"] for r in data["races"]] == list(KEYS)
            assert all(r["event"] == "earth" and r["applied"] == [r["commands"], 0, 0, 0]
                       for r in data["races"])
        print(stamp(), seed, i*DECISIONS, "committed", record["totals"]["elapsed_s"], flush=True)
    if not (folder / "done.json").exists():
        save(folder / "done.json", dict(seed=seed, samples=ROUNDS*DECISIONS, finished=stamp(),
                                        origin=sha(folder/"origin.json"), final=record))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=SEEDS)
    seed = parser.parse_args().seed
    log = EXTRAS / "logs" / NAME
    log.mkdir(parents=True, exist_ok=True)
    with (log / f"{seed}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(seed)
