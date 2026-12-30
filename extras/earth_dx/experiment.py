"""Exploratory Earth Biped. Immutable checkpoints outside the Tier 1 study."""
from pathlib import Path
import time

import gymnasium as gym
import torch

from tier1 import train
from tier1.common import (EXTRAS, SEEDS, of_state, read, rows, save, sha, source, stamp)
from tier1.sprint import panel

FIRST = SEEDS["biped"]
EXTRA = tuple(range(86204, 86221))
ROUNDS = train.ROUNDS["biped"]
BLOCK = train.SECTIONS["biped"]
DECISIONS = 6 * train.STEPS["biped"]
MEASURE = (BLOCK, 750, 1500, 2250, ROUNDS)
KEYS = tuple(range(91030100, 91030124))


class Displacement(gym.Wrapper):
    """Keep the T1 action, fall, reset and window semantics. Reward in metres."""
    @property
    def last(self):
        return self.env.last

    def step(self, action):
        assert self.env.w == 0
        x = float(self.env.data.qpos[0])
        obs, _, terminated, truncated, info = self.env.step(action)
        return obs, float(self.env.data.qpos[0]) - x, terminated, truncated, info


def origin(seed):
    r = train.receipt("biped", "T1", seed, None, ROUNDS, None, None)
    r["setup"]["gamma"] = 1.0
    r["implementation"].update(source("earth_dx/experiment.py", "tier1/sprint.py",
                                      "live/actors.py"))
    r.update(study="earth-dx-v1", reward="x_after - x_before", arm="displacement",
             schedule="T1", measures=list(MEASURE), keys=list(KEYS))
    return r


def block(folder, age):
    return folder / f"block-{age:04d}"


def verify(folder, age):
    path = block(folder, age)
    committed = read(path / "complete.json")
    assert committed["epoch"] == age
    assert committed["totals"]["used"] == [age * DECISIONS, 0, 0, 0]
    assert set(committed["files"]) == {"updates.json", "policy.pt", "resume.pt"}
    for name, digest in committed["files"].items():
        assert sha(path / name) == digest
    return committed


class Boundary(Exception):
    """Release this worker only after the requested full window has committed."""


def advance(folder, seed, start, end, interval=BLOCK):
    """Advance to a window boundary with the full 9M learning-rate schedule."""
    assert start < end <= ROUNDS and start % interval == end % interval == 0
    assert interval % train.SPANS["biped"] == 0
    spec = origin(seed)
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "origin.json").exists():
        assert not start
        save(folder / "origin.json", spec)
    assert read(folder / "origin.json") == spec
    m = train.initial("biped", "T1", seed, first=start // train.SPANS["biped"])
    m.env.envs = [Displacement(e) for e in m.env.envs]
    m.gamma = m.rollout_buffer.gamma = 1.0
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


def reference(archive, seed):
    """Read only the training receipts and four T1 actor files, never a test bank."""
    path = Path(archive) / f"{seed}-T1"
    record = read(path / "done.json")
    ledger, = [r for r in rows(EXTRAS / "tier1/evidence/accounting/histories.csv")
               if (r["line"], r["role"], r["block"]) == ("biped-running", "T1", str(seed))]
    assert record["init"] == ledger["initial"]
    assert record["checkpoints"][str(ROUNDS)] == ledger["actor"]
    assert record["samples"] == ROUNDS * DECISIONS and record["origin"] == sha(path / "origin.json")
    for i in MEASURE[1:]:
        assert sha(block(path, i) / "policy.pt") == record["checkpoints"][str(i)]
    return path, record


def score(policy, output, seed, age, arm):
    identity = dict(seed=seed, age=age, arm=arm, actor=sha(policy), protocol=origin(seed))
    if not output.exists():
        t = time.monotonic()
        races = panel("biped", policy, KEYS, events=("earth",))
        save(output, dict(identity=identity, races=races, elapsed_s=time.monotonic()-t,
                          finished=stamp()))
    data = read(output)
    assert data["identity"] == identity
    assert [r["key"] for r in data["races"]] == list(KEYS)
    assert all(r["event"] == "earth" and r["applied"][0] == r["commands"] for r in data["races"])
    return data["races"]
