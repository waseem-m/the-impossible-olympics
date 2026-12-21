"""Check training receipts, then assess all scheduled students on fixed starts."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from academy.analysis import save
from academy.environment import LESSONS, HOME
from academy.examine import examine
from academy.timetable import schedule
from academy.train import SLOT, sha
from memory import train
from memory.train import PILOT, PILOT_SEEDS, UPDATES, STEPS, REMIND, SLOTS, model_kwargs, rate
from running import WALK_XML


def receipt(root, arm, seed, weight, slots):
    path = root / f"{arm}-{seed}"
    setup = json.loads((path / "setup.json").read_text())
    data = json.loads((path / "complete.json").read_text())
    assert sha(path / "setup.json") == data["setup"]
    assert sha(path / "progress.csv") == data["log"]
    assert sha(WALK_XML) == setup["xml"]
    allowed = {sha(Path(train.__file__))}
    if slots == 60:
        # Historical pilot (827653d), before the targeted refresher was added.
        allowed.add("b7cd945bd119c84d58dd1cc224d58387f7457ce5f838de9407a42ca8d20b0613")
    assert setup["code"] in allowed
    for f, digest in setup["academy"].items():
        assert sha(HOME / f) == digest
    assert (setup["arm"], setup["seed"], setup["weight"]) == (arm, seed, weight)
    assert model_kwargs(seed)[0] == setup["settings"]
    kind = "revisit" if arm == "review" else "academy"
    order = schedule(kind, SLOTS, seed)
    if arm == "late":
        for _ in range(3):
            order.insert(-12, order.pop(9))
    order = order[:slots]
    assert order == setup["order"]
    counts = {k: order.count(k) * SLOT for k in LESSONS}
    assert counts == data["decision_counts"]
    assert data["reads"] == (slots - 12) * UPDATES * STEPS * REMIND
    assert data["optimizer_steps"] == slots * UPDATES * STEPS
    for mark, stamp in data["marks"].items():
        assert sha(path / (mark + ".pt")) == stamp
    bank = torch.load(path / "states.pt", map_location="cpu", weights_only=True)
    assert tuple(bank.shape) == (8192, 64) and (bank[:, 18] == 1).all()
    assert sha256(bank.numpy().tobytes()).hexdigest() == data["bank"]
    with (path / "progress.csv").open() as f:
        log = list(csv.DictReader(f))
    assert len(log) == slots * UPDATES
    for i, row in enumerate(log):
        assert int(row["update"]) == i + 1 and row["skill"] == order[i // UPDATES]
        assert float(row["lr"]) == rate(1 - (i + 1) / (SLOTS * UPDATES))
    return data


def check(root, arms, seed, slots):
    rows = {a: receipt(root, a, seed, w, slots) for a, w in arms.items()}
    for a, row in rows.items():
        for term in ["draws", "reads", "optimizer_steps"]:
            assert row[term] == rows["plain"][term]
        for mark in ["0", "9"]:
            assert row["marks"][mark] == rows["plain"]["marks"][mark]
        if a not in ("review", "late"):
            for term in ["teacher", "bank"]:
                assert row[term] == rows["plain"][term]
            assert row["marks"]["12"] == rows["plain"]["marks"]["12"]
        if slots == SLOTS:
            assert row["decision_counts"] == rows["plain"]["decision_counts"]
    return rows


def drift(path, slot, bank, teacher):
    def outputs(mark):
        values = torch.load(path / f"{mark}.pt", map_location="cpu", weights_only=True)
        x = bank
        for layer in ("mlp_extractor.policy_net.0", "mlp_extractor.policy_net.2", "action_net"):
            x = torch.nn.functional.linear(x, values[layer + ".weight"], values[layer + ".bias"])
            if layer != "action_net":
                x = torch.tanh(x)
        return x

    delta = outputs(slot) - outputs(teacher)
    return float(delta.square().mean().sqrt())


def examine_one(job):
    path, arm, seed, slot, skill, key = job
    row = examine((path / f"{slot}.pt", arm, slot // 3, skill, key))
    return dict(seed=seed, **row)


def grade(root, arms, seeds, slots, menu, dest, workers):
    dest.mkdir(parents=True, exist_ok=False)
    clock = monotonic()
    with get_context("fork").Pool(workers) as pool:
        for seed in seeds:
            stamps = check(root, arms, seed, slots)
            jobs, changes = [], []
            for arm in arms:
                path = root / f"{arm}-{seed}"
                bank = torch.load(path / "states.pt", map_location="cpu", weights_only=True)
                teacher = 9 if arm in ("review", "late") else 12
                for slot in sorted(map(int, stamps[arm]["marks"])):
                    if slot >= teacher:
                        changes.append(dict(arm=arm, seed=seed, slot=slot,
                                            rmse=drift(path, slot, bank, teacher)))
                for (slot, task), keys in sorted(menu(arm, seed).items()):
                    assert str(slot) in stamps[arm]["marks"]
                    jobs.extend((path, arm, seed, slot, task, k) for k in keys)
            assert len(set(jobs)) == len(jobs)
            scores = list(pool.imap(examine_one, jobs, chunksize=6))
            save(dest / f"{seed}.csv", scores)
            save(dest / f"{seed}-drift.csv", changes)
            print("graded", seed, len(scores), round(monotonic() - clock, 1), flush=True)


def pilot_menu(arm, seed):
    return {(u, t): range(400200, 400224) for u in (12, 36, 60)
            for t in ("stand", "recover", "run")}


def totals(path, seeds):
    counts = defaultdict(list)
    for s in seeds:
        with (path / f"{s}.csv").open() as f:
            for r in csv.DictReader(f):
                counts[(s, r["arm"], int(r["unit"]), r["skill"])].append(int(r["success"]))
    cells = [dict(seed=s, arm=a, unit=u, skill=t, passes=sum(x), starts=len(x))
             for (s, a, u, t), x in counts.items()]
    save(path / "pilot.csv", cells)
    for seed in seeds:
        for a in PILOT:
            print(seed, a, [[sum(counts[seed, a, u, t]) for t in ("stand", "recover", "run")]
                           for u in (4, 12, 20)])


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--pilot", required=True, action="store_true")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    dest = a.root / "grades"
    grade(a.root, PILOT, PILOT_SEEDS, 60, pilot_menu, dest, a.workers)
    totals(dest, PILOT_SEEDS)
