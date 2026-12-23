"""Matched Experiment C follow-up. Pause both live fits at the registered gates."""
import argparse
import multiprocessing as mp
from multiprocessing.connection import wait
from pathlib import Path
import subprocess
import time
import traceback

import torch

from archive_store import artifacts, workspace
from athlete_audit.benchmark import ROOT
from tier1.common import of_state, read, save, sha, stamp, store_state, versions, write_csv
from tier1_improvement.evaluate import score_job
from tier1_improvement.fit import Learner, REG, model_for
from tier1_improvement.run import reduce_scores

DESIGN = read(Path(__file__).with_suffix(".json"))
STEPS = 3000


class EndAtGate(Exception):
    """The paired evaluation did not authorize further simulator commands."""


class GatedLearner(Learner):
    def train(self):
        super().train()
        age = self.num_timesteps // STEPS
        if age in (75, 150):
            self.gate.send(("checkpoint", age))
            if not self.gate.recv():
                raise EndAtGate


def scout(seed, out, controls, record, code, gate):
    model = None
    try:
        path = out / f"seed-{seed}"
        path.mkdir()
        control = controls / "motor" / f"C-warm-{seed}"
        old = read(control/"origin.json")
        assert old["seed"] == seed and old["group"] == "C" and old["method"] == "warm"
        assert old["parent"] == record and versions() == old["versions"]
        model = model_for(seed, old["gamma"], old["lambda"], "warm", record, learner=GatedLearner)
        native = torch.load(ROOT/record["path"], map_location="cpu", weights_only=True)["log_std"]
        first = control/"age-000/policy.pt"
        assert sha(first) == read(control/"age-000/complete.json")["policy"]
        previous = torch.load(first, map_location="cpu", weights_only=True)
        initial = model.policy.state_dict()
        assert initial.keys() == previous.keys()
        assert all(torch.equal(initial[k], previous[k]) for k in initial)
        assert torch.isfinite(native).all() and native.shape == initial["log_std"].shape == (6,)
        assert not torch.equal(initial["log_std"], native)
        with torch.no_grad():
            model.policy.log_std.copy_(native)
        changed = model.policy.state_dict()
        assert torch.equal(changed["log_std"], native) and model.policy.log_std.requires_grad
        assert all(torch.equal(changed[k], previous[k]) for k in changed if k != "log_std")
        save(path/"origin.json", dict(**old, followup_revision=code, high_origin=sha(control/"origin.json"),
                                      high_initial=sha(first), initial_sigma=native.exp().tolist(),
                                      initial_log_std=native.tolist(),
                                      previous_sigma=previous["log_std"].exp().tolist()))
        model.gate, model.body, model.arm = gate, "biped", "T1"
        model.origin, model.path, model.logs = read(path/"origin.json"), path, []
        model.audit = dict(poses="", worlds="", first="", falls=0, slots=0, switches=0,
                           used=[0]*4, unbroken=[0]*4, elapsed_s=0., optimizer_s=0.)
        model.persist(0)
        gate.send(("checkpoint", 0))
        assert gate.recv()
        model.before, model.started = 0., time.monotonic()
        try:
            model.learn(900000, log_interval=None, reset_num_timesteps=False)
        except EndAtGate:
            assert model.num_timesteps == 450000
        age = model.num_timesteps // STEPS
        assert age in (150,300) and model._n_updates == 10*age
        assert model.audit["used"] == [model.num_timesteps,0,0,0]
        receipt = read(control/f"age-{age:03}"/"complete.json")
        snapshot = control / f"age-{age:03}" / "resume.pt"
        assert sha(snapshot) == receipt["resume"]
        corresponding = torch.load(snapshot, map_location="cpu", weights_only=True)["totals"]
        for field in ("poses","first","worlds","slots","used"):
            assert model.audit[field] == corresponding[field]
        save(path/"done.json", dict(seed=seed, age=age, samples=model.num_timesteps,
                                    optimizer_steps=model._n_updates*20,
                                    final=of_state(model.policy.state_dict()), audit=model.audit,
                                    exposure_control=sha(snapshot), finished=stamp()))
        gate.send(("checkpoint", "done"))
    except BaseException:
        gate.send(("error", traceback.format_exc()))
        raise
    finally:
        if model:
            model.env.close()
        gate.close()


def receive(channels, age):
    pending = set(channels.values())
    while pending:
        for pipe in wait(pending):
            message, payload = pipe.recv()
            if message == "error":
                raise RuntimeError(payload)
            assert (message,payload) == ("checkpoint",age)
            pending.remove(pipe)


def assess(row, parent):
    return (row["finishes"]/row["n"] >= parent["finishes"]/parent["n"]-.05
            and row["metres"] >= .95*parent["metres"])


def checkpoint_rows(out, controls, keys, record, age, frozen):
    combined = []
    for seed in DESIGN["seeds"]:
        folder = out/f"seed-{seed}"/f"age-{age:03}"
        policy = folder/"policy.pt"
        digest = sha(policy)
        assert digest == read(folder/"complete.json")["policy"]
        _, low = score_job(("native sigma",policy,record,keys))
        trace_path = controls/"evaluations"/f"C-warm-{seed}-age-{age:03}.json"
        high = read(trace_path)
        prior = controls/"motor"/f"C-warm-{seed}"/f"age-{age:03}"/"policy.pt"
        assert high["checkpoint"] == sha(prior)
        for rows in (low,high["rows"]):
            assert [row["key"] for row in rows] == keys
            assert [(r["start"],r["physics"],r["tape"]) for r in rows] == [
                (r["start"],r["physics"],r["tape"]) for r in frozen]
        if age == 0:
            assert [r["trace"] for r in low] == [r["trace"] for r in frozen]
        save(folder/"evaluation.json", dict(policy=digest, rows=low, matched_high=sha(trace_path)))
        for kind, rows in (("native",low),("high",high["rows"]),("frozen",frozen)):
            combined.append(dict(seed=seed,age=age,decisions=age*STEPS,condition=kind,
                                 **reduce_scores(rows)))
    return combined


def run(source):
    assert read(source/"complete.json")["decisions"] == 10800000
    reg = read(source/"registration.json")
    keys = reg["earth_keys"]
    assert keys == REG["earth_keys"] and DESIGN["seeds"] == REG["C_seeds"]
    frozen = read(source/"frozen.json")["Leap"]
    assert [r["key"] for r in frozen] == keys
    parent = reduce_scores(frozen)
    record = reg["references"]["Leap"]
    code = subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip()
    out = artifacts("leap-exploration-v1", expected=1 << 28)
    out.mkdir()
    save(out/"design.json", dict(**DESIGN, code=code, keys=keys, parent=record,
                                 frozen_receipt=sha(source/"frozen.json"),
                                 C_receipt=sha(source/"complete.json"), frozen=parent))
    ctx = mp.get_context("spawn")
    pipes, children = {}, []
    rows = []
    try:
        for seed in DESIGN["seeds"]:
            pipe, worker = ctx.Pipe()
            process = ctx.Process(target=scout,args=(seed,out,source,record,code,worker))
            process.start()
            worker.close()
            pipes[seed] = pipe
            children.append(process)
        for age in (0,75,150):
            receive(pipes,age)
            age_rows = checkpoint_rows(out,source,keys,record,age,frozen)
            rows.extend(age_rows)
            low = [row for row in age_rows if row["condition"]=="native"]
            for row in low:
                print(stamp(),f'{row["seed"]} {row["decisions"]}: {row["finishes"]}/{row["n"]}',
                      f'{row["metres"]:.2f} m',flush=True)
            advance = age < 150 or all(assess(row,parent) for row in low)
            if age == 150:
                save(out/"gate.json",dict(continue_to_900k=advance,
                                          passed={str(row["seed"]):assess(row,parent) for row in low}))
            for pipe in pipes.values():
                pipe.send(advance)
        receive(pipes,"done")
        final = 300 if advance else 150
        if advance:
            rows.extend(checkpoint_rows(out,source,keys,record,final,frozen))
        runs = [read(out/f"seed-{seed}"/"done.json") for seed in DESIGN["seeds"]]
        used = sum(r["samples"] for r in runs)
        assert used == 2*final*STEPS <= DESIGN["maximum_training_decisions"]
        endpoints = [r for r in rows if r["age"]==final and r["condition"]=="native"]
        write_csv(out/"results.csv",rows)
        save(out/"complete.json",dict(stop_age=final,decisions=used,runs=runs,
                                      preserved=all(assess(r,parent) for r in endpoints),
                                      improved=all(assess(r,parent) and r["metres"]>=1.05*parent["metres"]
                                                   for r in endpoints),finished=stamp()))
        print(stamp(),f"Stopped with {used:,} training decisions. Review required.",flush=True)
    finally:
        for pipe in pipes.values():
            pipe.close()
        for process in children:
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
                process.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--controls", type=Path, default=workspace()/"tier1-initial-tranche/extras/results/artifacts/tier1-improvement-initial-v1")
    args = parser.parse_args()
    run(args.controls)
