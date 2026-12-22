"""A quota of two independent bodies under each law at every motor tick."""
import argparse
from bisect import bisect_right
import json
from pathlib import Path
import time
import numpy as np
import torch as t
from . import course as c, pilot as p, learner as l

PHASE = "rotation"
ROUNDS = 64
KEYS = tuple(range(9503000, 9503016))
AUX = c.OUT / "paired"


def draw(seed, count):
    tape = np.empty((count, 8), np.int8)
    for k in range(2):
        rng = np.random.default_rng([49217, seed, k])
        lanes = rng.permutation(4)
        z = 0
        while z < count:
            for w in rng.permutation([1, 2, 3]):
                span = int(rng.integers(160, 331))
                tape[z:z + span, 4*k:4*k+4] = lanes
                z += span
                lanes[lanes == 0] = -1
                lanes[lanes == w] = 0
                lanes[lanes == -1] = w
    assert (np.sort(tape, axis=1) == np.repeat(np.arange(4), 2)).all()
    return tape


class Rotating(l.Practice):
    def __init__(self, seed, rounds=ROUNDS):
        self.tape = draw(seed, rounds*l.STEPS + c.LIMIT + 1)
        self.offset = [0] * l.LANES
        self.changes = []
        self.start_counts = np.zeros(4, dtype=int)
        for w in self.tape.T:
            self.changes.append([int(k + 1) for k in np.flatnonzero(np.diff(w))])
        super().__init__(seed)

    def restart(self, i):
        e = self.races[i]
        if self.count[i]:
            self.offset[i] += e.t
        offset = self.offset[i]
        key, _ = l.scenario(self.seed, i, self.count[i])
        self.count[i] += 1
        e.reset(options={"key": key, "event": "earth"})
        at = self.changes[i]
        sub = at[bisect_right(at, offset):bisect_right(at, offset + c.LIMIT - 1)]
        e.plan = tuple((j-offset, int(self.tape[j, i])) for j in (offset, *sub))
        e.schedule = dict(e.plan)
        e.world(e.schedule[0])
        self.start_counts[e.w] += 1
        if e.w:
            q, v = e.data.qpos.copy(), e.data.qvel.copy()
            c.mujoco.mj_resetData(e.model, e.data)
            e.data.qpos[:], e.data.qvel[:] = q, v
            c.mujoco.mj_forward(e.model, e.data)
        return c.body(e.obs())

    @t.no_grad()
    def collect(self, actor, value, steps=l.STEPS):
        elapsed = [o + e.t for o, e in zip(self.offset, self.races)]
        assert len(set(elapsed)) == 1
        start = elapsed[0]
        rows = super().collect(actor, value, steps)
        actual = rows[5].reshape(steps, l.LANES).numpy()
        np.testing.assert_array_equal(actual, self.tape[start:start + steps])
        return rows


def stamp():
    return dict(addendum=c.sha(c.HERE / "BALANCE.md"), code=c.sha(Path(__file__)))


def train(folder, a, s, rounds, guard):
    timer, cpu = time.monotonic(), time.process_time()
    dest = p.MODELS / folder.name / f"{s}-{a}"
    dest.mkdir(parents=True, exist_ok=False)
    trainer = l.setup(s)
    init = l.fingerprint([v.detach() for v in trainer[0].parameters()])
    runner = Rotating(s, rounds)
    clock = l.fingerprint([runner.tape])
    training, times = [], np.zeros(2)
    for j in range(1, rounds+1):
        guard()
        before = time.process_time()
        data = runner.collect(*trainer[:2])
        if j == 1:
            first = l.fingerprint(data)
        mid = time.process_time()
        diagnostics = l.update(a, data, *trainer)
        times += (mid - before, time.process_time() - mid)
        counts = np.bincount(data[5].numpy(), minlength=4)
        assert (counts == l.SIZE // 4).all()
        training.append(dict(
            seed=s, arm=a, step=j*l.SIZE, **diagnostics, **dict(zip(c.rn.WORLDS, counts)),
            **{f"to_{k}": n for k, n in zip(c.rn.WORLDS, runner.onsets)},
            **{f"start_{k}": n for k, n in zip(c.rn.WORLDS, runner.start_counts)},
            finishes=runner.finish, falls=runner.fall,
            saturation=(data[3].abs() > 1).float().mean().item(),
            reward=float(data[8].mean()),
        ))
        if j in (rounds//2, rounds):
            with (dest / f"{j}.pt").open("xb") as f:
                t.save(trainer[0].state_dict(), f)
            print(a, s, j, "balanced rounds", flush=True)
    runner.close()
    c.write_csv(folder / "training.csv", training)
    bill = dict(
        **p.version(), **stamp(), arm=a, seed=s, init=init, first=first, clock=clock,
        train=c.sha(folder / "training.csv"),
        final=c.sha(dest / f"{rounds}.pt"), halfway=c.sha(dest / f"{rounds//2}.pt"),
        decisions=rounds*l.SIZE, updates=rounds*l.SIZE//l.BATCH*l.EPOCHS,
        simulation_cpu=times[0], update_cpu=times[1],
        worker_cpu=time.process_time() - cpu, wall=time.monotonic() - timer,
        parameters=sum(v.numel() for v in trainer[0].parameters()))
    return dest, bill


def execute(args, guard=p.available):
    guard()
    phase, a, s, rounds, keys, events = args
    assert phase == PHASE
    folder = c.OUT / phase / f"{phase}-{s}-{a}"
    proof = folder / "complete.json"
    if proof.exists():
        doc = json.loads(proof.read_bytes())
        assert doc["stamp"] == stamp() and doc["version"] == p.version()
        assert doc["spec"] == json.loads(json.dumps(args))
        for file, digest in doc["eval"]["sums"].items():
            assert c.sha(folder / file) == digest
        if doc["fit"]:
            assert c.sha(folder / "training.csv") == doc["fit"]["train"]
            for age in (rounds//2, rounds):
                sub = AUX / folder.name / str(age)
                assert c.sha(sub / "receipt.json") == doc["paired"][str(age)]
                assert c.sha(sub / "runs.csv") == json.loads((sub / "receipt.json").read_bytes())["sums"]["runs.csv"]
        return
    folder.mkdir(parents=True, exist_ok=False)
    bill, last, pairs = None, None, {}
    if s:
        dest, bill = train(folder, a, s, rounds, guard)
        for age in (rounds//2, rounds):
            sub = AUX / folder.name / str(age)
            sub.mkdir(parents=True, exist_ok=False)
            last = dest / f"{age}.pt"
            record = p.examine(a, s, last, p.KEYS, events, sub, guard)
            c.note(sub / "receipt.json", dict(**record, model=c.sha(last), age=age))
            pairs[str(age)] = c.sha(sub / "receipt.json")
    else:
        assert a in c.NO_NOTICE
    test = p.examine(a, s, last, keys, events, folder, guard)
    c.note(proof, dict(spec=args, stamp=stamp(), version=p.version(), paired=pairs, fit=bill, eval=test))
    print(folder.name, "sealed", flush=True)


def jobs():
    return p.jobs(phase=PHASE, rounds=ROUNDS, keys=KEYS)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--workers", type=int, default=1)
    p.run(arg.parse_args().workers, task=execute, entries=jobs())
