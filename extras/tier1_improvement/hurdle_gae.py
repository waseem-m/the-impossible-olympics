"""Run the early, paired Wide/WideShort replication with the original PPO schedule."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import math
from pathlib import Path
import subprocess

import torch

from actors import actor
from archive_store import artifacts, workspace
from athlete_audit.benchmark import geometry_hash, reader
from clinic import visitors
from practice import train
from tier1.common import of_state, read, rows, save, sha, stamp, versions
from tier1.obstacles import Track, card, ordinary

DESIGN = read(Path(__file__).with_suffix(".json"))
ARCHIVE = workspace()/"extras/results"
ROOT = Path(__file__).resolve().parents[2]
END = DESIGN["ages"][-1]
TENSOR_FIELDS = {"observations", "actions", "rewards", "episode_starts", "values", "log_probs"}


def root():
    return artifacts("biped-gae-replication-v1", expected=1 << 29)


def archived_inputs(probes):
    table = {r["checkpoint"]:r for r in rows(ROOT/"docs/plans/evidence/wide-age-gate.csv")}
    configurations = {}
    for arm in DESIGN["lambda"]:
        folder = ARCHIVE/"horizon"/arm
        spec = read(folder/"config.json")
        assert sha(folder/"config.json") == table[f"horizon/{arm}/384"]["config_sha256"]
        assert sha(folder/"0.pt") == spec["initial"]
        assert sha(probes/arm/"0.pt") == spec["initial"]
        assert sha(probes/arm/"first.json") == sha(folder/"first.json")
        assert spec["cfg"]["rounds"] == DESIGN["original_schedule_updates"]
        assert spec["steps"] == DESIGN["original_schedule_updates"]*DESIGN["rollout_commands"]
        for archived, live in (("torch","torch"),("mujoco","mujoco"),("sb3","sb3"),
                               ("numpy","numpy"),("gym","gymnasium")):
            assert spec[archived] == versions()[live]
        configurations[arm] = spec
    wide, short = (configurations[k] for k in ("wide","wideShort"))
    assert set(wide["cfg"]) == set(short["cfg"])
    assert {k for k in wide["cfg"] if wide["cfg"][k] != short["cfg"][k]} == {"lam"}
    assert set(wide["args"]) == set(short["args"])
    assert {k for k in wide["args"] if wide["args"][k] != short["args"][k]} == {"gae_lambda"}
    assert wide["source_hashes"] == short["source_hashes"]
    parent_name = "reserve/again/384"
    path = ARCHIVE/(parent_name+".pt")
    assert sha(path) == wide["parent"] == short["parent"] == table[parent_name]["checkpoint_sha256"]
    references = {}
    for name in (parent_name,"horizon/wide/1536","horizon/wideShort/1536"):
        path = ARCHIVE/(name+".pt")
        config = path.parent/"config.json"
        assert sha(path) == table[name]["checkpoint_sha256"]
        assert sha(config) == table[name]["config_sha256"]
        references[name] = dict(path=str(path), sha256=sha(path), config_sha256=sha(config),
                               recipe=read(config)["cfg"])
    return configurations, references


def fit(job, *, ages=None, checkpoint_hook=None):
    ages = DESIGN["ages"] if ages is None else ages
    end = ages[-1]
    name, seed, arm, config, folder = job
    original = config["cfg"]
    recipe = dict(original, seed=seed, init=str(workspace()/"extras"/original["init"]))
    assert recipe["lam"] == DESIGN["lambda"][arm] and recipe["gamma"] == .998
    train((name,recipe), archive=folder, stop_after=end, checkpoints=ages[1:],
          checkpoint_hook=checkpoint_hook)
    result = folder/name
    receipt = read(result/"done.json")
    live = read(result/"config.json")
    assert live["args"] == dict(config["args"], seed=seed)
    assert live["net"] == config["net"] and live["optimizer"] == config["optimizer"]
    assert live["parent"] == config["parent"] and live["torch"] == config["torch"]
    assert live["executed_steps"] == receipt["steps"] == end*DESIGN["rollout_commands"]
    assert receipt["final"] == sha(result/f"{end}.pt")
    progress = rows(result/"progress.csv")
    assert len(progress) == end
    for i,row in enumerate(progress,1):
        assert int(row["round"]) == i and int(row["steps"]) == i*DESIGN["rollout_commands"]
        expected = original["floor"] + (1-i/original["rounds"])*(original["lr"]-original["floor"])
        assert math.isclose(float(row["learning_rate"]),expected,rel_tol=0,abs_tol=1e-14)
        assert int(row["earth"]) == int(row["steps"])
        assert sum(int(row[k]) for k in ("moon","ice","leg")) == 0
    return dict(job=name, seed=seed, arm=arm, **receipt, init=of_state(torch.load(result/"0.pt",weights_only=True)),
                config=sha(result/"config.json"), checkpoints={str(a):sha(result/f"{a}.pt") for a in ages},
                first=read(result/"first.json"), progress=sha(result/"progress.csv"))


def train_batch(out, jobs, workers, *, ages=None, checkpoint_hook=None):
    ages = DESIGN["ages"] if ages is None else ages
    with ProcessPoolExecutor(workers) as pool:
        pending = [pool.submit(fit, job, ages=ages, checkpoint_hook=checkpoint_hook) for job in jobs]
        fits = []
        for current in as_completed(pending):
            receipt = current.result()
            fits.append(receipt)
            print(stamp(),receipt["job"],receipt["steps"],round(receipt["wall"],1),flush=True)
    fits.sort(key=lambda r:(r["seed"],r["arm"]))
    for seed in DESIGN["training_seeds"]:
        a,b = (r for r in fits if r["seed"] == seed)
        assert a["init"] == b["init"]
        assert all(a["first"][k] == b["first"][k] for k in TENSOR_FIELDS)
        assert a["first"]["advantages"] != b["first"]["advantages"]
        assert a["first"]["returns"] != b["first"]["returns"]
    assert len({r["init"] for r in fits}) == len(DESIGN["training_seeds"])
    assert sum(r["steps"] for r in fits) == len(jobs)*ages[-1]*DESIGN["rollout_commands"]
    save(out/"fits.json", fits)


def judge(path, cfg, key, panel, *, plan=None):
    t = Track("biped",card("spring")["cfg"])
    t.begin(key,ordinary("biped",key,panel) if plan is None else plan)
    e = t.e
    stamp = geometry_hash(e)
    sense,sensor = reader(dict(recipe=cfg,schema="legacy",view="",body="biped"),
                          e,12,running=False)
    act = actor(path)
    while not e.stop:
        visitors.move(e,sensor,act(sense()))
    row = t.verdict(check=key == DESIGN["development_keys"][0])
    detail = t.detail
    if row["legal"]:
        failure = "legal"
    elif row["hit"]:
        failure = "contact"
    elif row["fall"]:
        during_landing = any(d["clean"] and d["off"] >= 0 and d["land"] >= 0
                             and 0 <= row["stop"]-d["land"] <= 100 for d in detail)
        failure = "landing_fall" if during_landing else "other_fall"
    elif row["timeout"]:
        failure = "timeout"
    else:
        failure = "missed_clearance"
    return dict(**row,key=key,panel=panel,physics=stamp,failure=failure,bars=detail)


def score(job):
    name,path,cfg,digest,out = job
    assert sha(path) == digest
    start = Path(out)/f"{name}.json"
    if start.exists():
        old = read(start)
        assert old["checkpoint"] == digest
        return old
    records = [judge(path,cfg,k,p) for k in DESIGN["development_keys"] for p in DESIGN["panels"]]
    answer = dict(name=name,checkpoint=digest,rows=records)
    save(start,answer)
    return answer


def evaluate(out, workers):
    registration = read(out/"registration.json")
    fits = read(out/"fits.json")
    target = out/"evaluation"
    target.mkdir(exist_ok=True)
    jobs = []
    for fit in fits:
        folder = out/"fits"/fit["job"]
        cfg = read(folder/"config.json")["cfg"]
        for age in registration["ages"]:
            jobs.append((f'{fit["job"]}-a{age:03}',folder/f"{age}.pt",
                         cfg,fit["checkpoints"][str(age)],target))
    for name,x in registration["references"].items():
        jobs.append((name.replace("/","-"),Path(x["path"]),x["recipe"],x["sha256"],target))
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(score,jobs))
    fingerprints = {}
    commands = 0
    for result in results:
        assert len(result["rows"]) == len(DESIGN["panels"])*len(DESIGN["development_keys"])
        for r in result["rows"]:
            fingerprint = r["start"],r["physics"]
            assert fingerprints.setdefault((r["key"],r["panel"]),fingerprint) == fingerprint
            commands += r["commands"]
    for seed in DESIGN["training_seeds"]:
        a,b = (read(target/f"{seed}-{arm}-a000.json") for arm in DESIGN["lambda"])
        assert a["rows"] == b["rows"]
    save(out/"scoring.json",dict(policies=len(results),races=sum(len(r["rows"]) for r in results),
                                commands=commands,evaluations={r["name"]:sha(target/f'{r["name"]}.json')
                                                              for r in results},finished=stamp()))


def run(workers):
    out = root()
    probes = out.parent/"biped-gae-preflight-v1"
    configs, references = archived_inputs(probes)
    out.mkdir()
    rev = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    save(out/"registration.json",dict(**DESIGN,code=rev,references=references,
                                      configs=configs,preflight={arm:sha(probes/arm/"first.json") for arm in configs},
                                      versions=versions()))
    jobs = [(f"{seed}-{arm}",seed,arm,configs[arm],out/"fits") for seed in DESIGN["training_seeds"] for arm in configs]
    assert len(jobs)*END*DESIGN["rollout_commands"] == DESIGN["maximum_fitting_commands"]
    train_batch(out,jobs,workers)
    evaluate(out,workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=6,choices=range(1,7))
    parser.add_argument("--evaluation-only",action="store_true")
    args = parser.parse_args()
    if args.evaluation_only:
        evaluate(root(),args.workers)
    else:
        run(args.workers)
