"""Full original-schedule replication of the six registered Experiment B careers."""
import argparse
from pathlib import Path
import random
import subprocess
import time

import cloudpickle
import numpy as np
import torch

from archive_store import artifacts, workspace
from tier1.common import of_state, read, rows, safe_write, save, sha, stamp
from tier1_improvement import hurdle_gae as b

AGES = [0, 96, 192, 288, 384, *range(512, 1537, 128)]
SNAPSHOTS = (384, 768, 1152, 1536)
BASE = workspace()/"biped-hurdle-gae/extras/results/artifacts"


def checkpoint(age, model, folder):
    old = BASE/"biped-gae-replication-v1/fits"/folder.name
    if age == 384:
        archive = torch.load(old/"384.pt", weights_only=True)
        assert of_state(archive) == of_state(model.policy.state_dict()), folder.name
        assert read(old/"first.json") == read(folder/"first.json")
        save(folder/"parity-384.json", dict(checkpoint=sha(folder/"384.pt"), original=sha(old/"384.pt"),
                                            tensors=of_state(archive), first=sha(old/"first.json")))
        print(stamp(),folder.name,"verified exact update 384 weights",flush=True)
    if age in SNAPSHOTS:
        # Local trusted archive: cloudpickle retains MuJoCo simulation and Gym lane RNG state.
        packet = dict(states=cloudpickle.dumps(model.env.envs), policy=model.policy.state_dict(),
                      optimizer=model.policy.optimizer.state_dict(), torch_rng=torch.get_rng_state(),
                      numpy_rng=np.random.get_state(), python_rng=random.getstate(),
                      obs=model._last_obs, episode_starts=model._last_episode_starts,
                      decisions=model.num_timesteps, updates=model._n_updates,
                      progress=model._current_progress_remaining, total=model._total_timesteps,
                      collector_seed=model.seed)
        path=folder/f"{age}-recovery.pt"
        safe_write(path,lambda f:torch.save(packet,f))
        save(folder/f"{age}-recovery.json",dict(sha256=sha(path),age=age,
                                              decisions=model.num_timesteps))


def run(workers, *, score_only=False):
    begin=time.monotonic()
    out=artifacts("full-biped-gae-v1",expected=2 << 30)
    if not score_only:
        configurations,references=b.archived_inputs(BASE/"biped-gae-preflight-v1")
        out.mkdir()
        design=dict(**b.DESIGN)
        design.update(ages=AGES,maximum_fitting_commands=6*1536*4096,
                      code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                      references=references,configs=configurations,started=stamp())
        save(out/"registration.json",design)
        jobs=[(f"{seed}-{arm}",seed,arm,cfg,out/"fits")
              for seed in b.DESIGN["training_seeds"] for arm,cfg in configurations.items()]
        b.train_batch(out,jobs,workers,ages=AGES,checkpoint_hook=checkpoint)
        for job in jobs:
            folder=out/"fits"/job[0]
            old=BASE/"biped-gae-replication-v1/fits"/job[0]
            left=rows(folder/"progress.csv")[:384]
            right=rows(old/"progress.csv")
            assert len(left)==len(right)==384
            assert all({k:v for k,v in a.items() if k!="wall"} ==
                       {k:v for k,v in r.items() if k!="wall"} for a,r in zip(left,right)),job[0]
        save(out/"training-time.json",dict(wall_s=time.monotonic()-begin,finished=stamp(),
                                           exact_numeric_updates=384,commands=6*1536*4096))
    b.evaluate(out,workers)
    for arm in b.DESIGN["lambda"]:
        for seed in b.DESIGN["training_seeds"]:
            name=f"{seed}-{arm}-a384.json"
            old=read(BASE/"biped-gae-replication-v1/evaluation"/name)
            new=read(out/"evaluation"/name)
            assert old["rows"] == new["rows"]
    print(stamp(),"Full Experiment B complete, including 384-score and training parity.",flush=True)


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--workers",type=int,default=6)
    ap.add_argument("--score-only",action="store_true")
    a=ap.parse_args()
    run(a.workers,score_only=a.score_only)
