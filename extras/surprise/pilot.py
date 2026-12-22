"""Finite, paired Switch pilot. Run from extras. Bulk models and logs are separate."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
import os
from pathlib import Path
import time

import numpy as np
import torch as t
from archive_store import bind
from . import learner as l, course as c

PILOT = (9511, 9512)
ROUNDS = 32
KEYS = tuple(range(9502000, 9502008))
MODELS = c.OUT / "models"


def version():
    return dict(**c.provenance(), learner=c.sha(Path(l.__file__)),
                protocol=c.sha(c.HERE / "PLAN.md"), pilot=c.sha(Path(__file__)))


def fit(folder, arm, seed, rounds, guard):
    """One small unit of recovery. Interrupted work stays in a separate attempt."""
    timer, cpu = time.monotonic(), time.process_time()
    checkpoint = MODELS / folder.name / f"{seed}-{arm}"
    checkpoint.mkdir(parents=True, exist_ok=False)
    actor, value, optim, shuffle = l.setup(seed)
    runner = l.Practice(seed)
    notes = []
    timings = np.zeros(2)
    initial = l.fingerprint([p.detach().numpy() for p in actor.parameters()])
    for j in range(1, rounds + 1):
        guard()
        start = time.process_time()
        data = runner.collect(actor, value)
        if j == 1:
            first = l.fingerprint(data)
        next_time = time.process_time()
        diagnostics = l.update(arm, data, actor, value, optim, shuffle)
        timings += [next_time - start, time.process_time() - next_time]
        counts = np.bincount(data[5].numpy(), minlength=4)
        notes.append(dict(seed=seed, arm=arm, step=j*l.SIZE, **diagnostics,
            **dict(zip(c.rn.WORLDS, counts)), **{f"to_{name}": n for name, n in
            zip(c.rn.WORLDS, runner.onsets)}, finishes=runner.finish, falls=runner.fall,
            saturation=(data[3].abs() > 1).float().mean().item(),
            reward=float(data[8].mean())))
        if j in (rounds // 2, rounds):
            with (checkpoint / f"{j}.pt").open("xb") as f:
                t.save(actor.state_dict(), f)
            print(seed, arm, j, "rounds recorded", flush=True)
    runner.close()
    csv_file = folder / "training.csv"
    c.write_csv(csv_file, notes)
    return checkpoint / f"{rounds}.pt", dict(
        **version(), arm=arm, seed=seed, init=initial, first=first, train=c.sha(csv_file),
        final=c.sha(checkpoint / f"{rounds}.pt"), halfway=c.sha(checkpoint / f"{rounds//2}.pt"),
        decisions=rounds*l.SIZE, updates=rounds*l.SIZE//l.BATCH*l.EPOCHS,
        simulation_cpu=timings[0], update_cpu=timings[1],
        worker_cpu=time.process_time() - cpu, wall=time.monotonic() - timer,
        parameters=sum(a.numel() for a in actor.parameters()))


@t.no_grad()
def deploy(e, actor, key, event, capture=None):
    schedule = c.plan(event, key)
    obs = c.reset(e, key, schedule)
    origin = c.state_digest(e)
    history = l.History(c.body(obs))
    trajectory = c.sha256()
    x = [e.x]
    reads = np.zeros((4, 5))
    if capture:
        capture(e, None)
    while True:
        scores = l.candidates(history.b)
        w = actor(t.from_numpy(history.b), t.from_numpy(history.frames))
        command = l.combine(scores, w).clamp(-1, 1).numpy()
        # The evaluator can score the decision. No label enters the history.
        row = reads[e.w]
        row[0] += 1
        row[1:4] += w.numpy()
        row[4] += np.square(command - scores[e.w].clamp(-1, 1).numpy()).sum()
        trajectory.update(command.tobytes())
        obs, _, done, _, _ = e.step(command)
        trajectory.update(e.data.qpos.tobytes())
        trajectory.update(e.data.qvel.tobytes())
        history.push(c.body(obs), command)
        x.append(e.x)
        if capture:
            capture(e, w.numpy())
        if done:
            break
    return dict(**c.measure(key, event, schedule, x, e.fallen), start=origin,
                whole=trajectory.hexdigest()), reads


def examine(arm, seed, checkpoint, keys, events, folder, guard):
    timer, cpu = time.monotonic(), time.process_time()
    e = c.environment()
    scores, behaviour = [], []
    if checkpoint:
        controller = l.Net(True)
        controller.load_state_dict(t.load(checkpoint, weights_only=True, map_location="cpu"))
        controller.eval()
    for key in keys:
        guard()
        for event in events:
            if checkpoint:
                row, reads = deploy(e, controller, key, event)
                for name, r in zip(c.rn.WORLDS, reads):
                    behaviour.append(dict(arm=arm, seed=seed, key=key, event=event,
                        law=name, ticks=int(r[0]), moon_sum=r[1], ice_sum=r[2], leg_sum=r[3],
                        motor_sse=r[4]))
            else:
                row = c.native(e, arm, event, key)
                for field in ("early", "prefix", "mode"):
                    del row[field]
            scores.append(dict(arm=arm, seed=seed, **row))
    e.close()
    paths = {"runs.csv": scores}
    if behaviour:
        paths["behaviour.csv"] = behaviour
    for name, rows in paths.items():
        c.write_csv(folder / name, rows)
    return dict(sums={name: c.sha(folder / name) for name in paths},
                worker_cpu=time.process_time() - cpu, wall=time.monotonic() - timer,
                decisions=sum(s["stop"] for s in scores))


def available():
    if os.name == "posix" and hasattr(os, "sched_setscheduler"):
        os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))


def job(args, guard=available):
    phase, arm, seed, rounds, keys, events = args
    guard()
    tag = f"{phase}-{seed}-{arm}"
    folder = c.OUT / phase / tag
    record = folder / "complete.json"
    if record.exists():
        info = json.loads(record.read_text())
        assert info["version"] == version()
        assert info["spec"] == json.loads(json.dumps(args))
        assert all(c.sha(folder / f) == s for f, s in info["eval"]["sums"].items())
        if info["fit"]:
            assert c.sha(MODELS / tag / f"{seed}-{arm}/{rounds}.pt") == info["fit"]["final"]
            assert c.sha(folder / "training.csv") == info["fit"]["train"]
        return
    folder.mkdir(parents=True, exist_ok=False)
    checkpoint, training = None, None
    if arm in l.ARMS:
        checkpoint, training = fit(folder, arm, seed, rounds, guard)
    else:
        assert arm in c.NO_NOTICE and seed == 0
    outcomes = examine(arm, seed, checkpoint, keys, events, folder, guard)
    c.note(record, dict(version=version(), spec=args, fit=training, eval=outcomes))
    print(tag, "sealed", flush=True)


def jobs(phase="pilot", arms=l.ARMS, seeds=PILOT, rounds=ROUNDS, keys=KEYS, events=c.rn.EVENTS):
    order = [(a, s) for s in seeds for a in (arms if s % 2 else arms[::-1])]
    return [(phase, arm, seed, rounds, keys, events)
            for arm, seed in order + [(a, 0) for a in c.NO_NOTICE]]


def run(workers, task=job, entries=None):
    assert 1 <= workers <= 8
    available()
    bind(MODELS, expected=40 * 2**20)
    entries = entries or jobs()
    with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as pool:
        list(pool.map(task, entries))
    print("All requested units sealed", flush=True)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--workers", type=int, default=1)
    run(p.parse_args().workers)
