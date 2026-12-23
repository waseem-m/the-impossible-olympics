"""Run only the approved preflight and matched A/C pilots."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from statistics import fmean
import subprocess

import torch

from archive_store import artifacts
from athlete_audit.benchmark import ROOT
from tier1.common import read, save, sha, stamp, write_csv
from tier1_improvement.evaluate import (PREFLIGHT, REFERENCES, archived, check_ppo, parity,
                                        probe_job, references, score_job)
from tier1_improvement.fit import ACTOR, AGES, REG, fit


def root():
    return artifacts("tier1-improvement-initial-v1", expected=1 << 29)


def revision():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def preflight(out, workers):
    out.mkdir()
    refs = references()
    jobs = [(name, refs[name], key, event, stochastic)
            for name in PREFLIGHT for key in REG["preflight_keys"]
            for event in ("earth", "moon_ice") for stochastic in (False, True)]
    save(out/"registration.json", dict(**REG, references=refs, execution_revision=revision()))
    probes = check_ppo()
    history = archived()
    parent = "Leap"
    errors = {}
    try:
        check = parity(refs[parent])
    except (AssertionError, ValueError, RuntimeError) as err:
        errors[parent] = repr(err)
        parent = "Switch"
        check = parity(refs[parent])
    with ProcessPoolExecutor(workers) as pool:
        measurements = list(pool.map(probe_job, jobs))
    for key in REG["preflight_keys"]:
        for event in ("earth", "moon_ice"):
            match = [r for r in measurements if r["key"] == key and r["event"] == event]
            assert len({(r["start"], r["physics"], r["tape"]) for r in match}) == 1
    commands = (sum(r["commands"] + r.get("comparison_commands", 0) for r in measurements)
                + check["commands"] + probes["sanity_commands"])
    assert commands <= REG["budget"]["preflight_commands"]
    save(out/"preflight.json", dict(parent=parent, errors=errors, parity=check, commands=commands,
                                   ppo=probes, historical=history, measurements=measurements,
                                   finished=stamp()))
    print(f"Preflight passed. {len(measurements)} races, {commands} commands, C parent {parent}.", flush=True)


def spec(group, condition, seed, gamma, lam, method):
    return dict(group=group, condition=condition, seed=seed, gamma=gamma,
                **{"lambda": lam}, method=method)


def fit_batch(pool, out, specifications, record, rev):
    futures = {pool.submit(fit, (s, out/"motor"/identifier(s), record, rev)): s for s in specifications}
    for future in as_completed(futures):
        result = future.result()
        print(stamp(), identifier(result), result["samples"], "decisions",
              round(result["totals"]["elapsed_s"], 1), "seconds", flush=True)


def identifier(s):
    return f'{s["group"]}-{s["condition"]}-{s["seed"]}'


def reduce_scores(rows):
    return dict(n=len(rows), finishes=sum(r["survive"] for r in rows),
                metres=fmean(r["metres"] for r in rows), time=fmean(r["time"] for r in rows),
                d2=fmean(r["d2"] for r in rows), d5=fmean(r["d5"] for r in rows),
                pitch=fmean(r["pitch_rms"] for r in rows),
                early_fall_2=sum(r["early_fall_2"] for r in rows),
                early_fall_5=sum(r["early_fall_5"] for r in rows))


def metrics(s, rows, age):
    return dict(**s, age=age, decisions=age*3000, **reduce_scores(rows))


def evaluate(pool, out, specs, parent=None):
    jobs = []
    pointers = {}
    rows = []
    for s in specs:
        group = identifier(s)
        for age in AGES:
            folder = out/"motor"/group/f"age-{age:03}"
            path = folder/"policy.pt"
            expected = read(folder/"complete.json")["policy"]
            assert sha(path) == expected
            if parent and age == 0 and s["method"] == "warm":
                loaded = torch.load(path, weights_only=True)
                original = torch.load(ROOT/parent["path"], weights_only=True)
                assert all(torch.equal(loaded[name], original[name]) for name in ACTOR)
            k = f"{group}-age-{age:03}"
            jobs.append((k, path, parent or dict(schema="tier1"), REG["earth_keys"]))
            pointers[k] = (s, age, expected)
    pending = []
    for job in jobs:
        key = job[0]
        path = out/"evaluations"/f"{key}.json"
        if path.exists():
            receipt = read(path)
            s, age, digest = pointers[key]
            assert receipt["checkpoint"] == digest
            assert [r["key"] for r in receipt["rows"]] == REG["earth_keys"]
            rows.append(metrics(s, receipt["rows"], age))
        else:
            pending.append(job)
    for key, result in pool.map(score_job, pending):
        s, age, digest = pointers[key]
        save(out/"evaluations"/f"{key}.json", dict(checkpoint=digest, rows=result,
                                                    evaluation_revision=revision()))
        rows.append(metrics(s, result, age))
    return rows


def choose_a(rows):
    end = {(r["seed"], r["condition"]):r for r in rows if r["age"] == 300}
    pairs = REG["A_seeds"]
    choices = []
    contrast = []
    for i, (gamma, lam) in enumerate(REG["A_cells"][1:], 1):
        a = [end[seed, f"cell{i}"] for seed in pairs]
        b = [end[seed, "cell0"] for seed in pairs]
        finish = [x["finishes"]/x["n"]-y["finishes"]/y["n"] for x, y in zip(a, b)]
        time = [x["time"]-y["time"] for x, y in zip(a, b)]
        distance = fmean(x["metres"] for x in a)/fmean(y["metres"] for y in b)-1
        qualifies = ((fmean(finish) >= .15 and min(finish) > 0)
                     or (fmean(time) >= 2 and min(time) > 0)) and distance >= -.05
        contrast.append(dict(cell=i, gamma=gamma, gae_lambda=lam, finish_delta=finish,
                             time_delta=time, relative_distance=distance, qualifies=qualifies))
        if qualifies:
            choices.append((i == 3, -fmean(finish), -fmean(time), -distance, i))
    selected = min(choices)[-1] if choices else 0
    return dict(selected=selected, settings=REG["A_cells"][selected], contrasts=contrast)


def c_gate(rows, frozen):
    end = {(r["seed"],r["method"],r["age"]):r for r in rows}
    baseline = reduce_scores(frozen)
    tests = []
    for seed in REG["C_seeds"]:
        halfway = end[seed, "warm", 150]
        warm = end[seed, "warm", 300]
        fresh = end[seed, "fresh", 300]
        at_half = halfway["finishes"]/halfway["n"]
        w, f = warm["finishes"]/warm["n"], fresh["finishes"]/fresh["n"]
        parent_finish = baseline["finishes"]/baseline["n"]
        delta = warm["metres"]/baseline["metres"]-1
        better = (w-f >= .15 or warm["time"]-fresh["time"] >= 2)
        retain = (w-parent_finish >= -.05 and delta >= -.05)
        tests.append(dict(seed=seed, halfway_finish=at_half, finish_delta_fresh=w-f,
                          time_delta_fresh=warm["time"]-fresh["time"],
                          finish_delta_parent=w-parent_finish, relative_distance_parent=delta,
                          useful=(at_half >= .8 and better and retain),
                          improved=(w-parent_finish >= -.05 and delta >= .05)))
    return dict(per_seed=tests, useful=all(x["useful"] for x in tests),
                improved=all(x["improved"] for x in tests))


def execute(out, workers):
    reg = read(out/"registration.json")
    probes = read(out/"preflight.json")
    assert reg["plan_revision"] == REG["plan_revision"]
    rev = revision()
    specifications_a = [spec("A", f"cell{i}", seed, gamma, lam, "fresh")
                        for i,(gamma,lam) in enumerate(REG["A_cells"]) for seed in REG["A_seeds"]]
    assert (len(specifications_a)+4)*900000 == REG["budget"]["fitting_decisions"]
    with ProcessPoolExecutor(workers) as pool:
        ref_specs = [(n, ROOT/reg["references"][n]["path"], reg["references"][n], REG["earth_keys"])
                     for n in REFERENCES]
        if (out/"frozen.json").exists():
            frozen = read(out/"frozen.json")
        else:
            frozen = dict(pool.map(score_job, ref_specs))
            save(out/"frozen.json", frozen)
        assert set(frozen) == set(REFERENCES)
        assert all([r["key"] for r in rows] == REG["earth_keys"] for rows in frozen.values())
        if rev == reg["execution_revision"]:
            fit_batch(pool, out, specifications_a, None, rev)
        else:
            # An evaluator-only correction may reuse already completed A careers.
            # A revision change cannot quietly resume, train or replace an A job.
            for s in specifications_a:
                path = out/"motor"/identifier(s)
                origin, done = read(path/"origin.json"), read(path/"done.json")
                assert origin["code"] == reg["execution_revision"]
                assert all(origin[key] == done[key] == value for key,value in s.items())
                assert done["samples"] == 900000
            print(stamp(), "Reusing all eight completed A fits before repaired evaluation.", flush=True)
        rows_a = evaluate(pool, out, specifications_a)
        selection = choose_a(rows_a)
        if (out/"A-selection.json").exists():
            assert read(out/"A-selection.json") == selection
        else:
            save(out/"A-selection.json", selection)
        print(stamp(), "A evaluated, C settings", selection["settings"], flush=True)
        gamma, lam = selection["settings"]
        specifications_c = [spec("C", method, seed, gamma, lam, method)
                            for method in ("warm","fresh") for seed in REG["C_seeds"]]
        fit_batch(pool, out, specifications_c, reg["references"][probes["parent"]], rev)
        rows_c = evaluate(pool, out, specifications_c, reg["references"][probes["parent"]])
    write_csv(out/"per-seed-learning.csv", rows_a+rows_c)
    final = c_gate(rows_c, frozen[probes["parent"]])
    runs = [read(out/"motor"/identifier(s)/"done.json") for s in specifications_a+specifications_c]
    assert sum(r["samples"] for r in runs) == REG["budget"]["fitting_decisions"]
    assert sum(r["updates"] for r in runs) == 3600
    assert sum(r["optimizer_steps"] for r in runs) == 720000
    for seed in REG["A_seeds"]+REG["C_seeds"]:
        paired = [r for r in runs if r["seed"] == seed]
        assert len({r["totals"]["poses"] for r in paired}) == 1
        assert len({r["totals"]["worlds"] for r in paired}) == 1
    key_fingerprints = {}
    eval_commands = 0
    for scores in [*frozen.values(), *(read(p)["rows"] for p in sorted((out/"evaluations").glob("*.json")))]:
        for row in scores:
            fingerprint = row["start"], row["physics"], row["tape"]
            assert key_fingerprints.setdefault(row["key"],fingerprint) == fingerprint
            eval_commands += row["commands"]
    save(out/"complete.json", dict(decisions=sum(r["samples"] for r in runs), C=final,
                                  A=selection, evaluation_commands=eval_commands,
                                  worker_seconds=sum(r["totals"]["elapsed_s"] for r in runs),
                                  finished=stamp(), runs=runs))
    print(stamp(), "Approved tranche finished.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("preflight","execute"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error("use 1 to 8 CPU workers")
    (preflight if args.phase == "preflight" else execute)(root(), args.workers)
