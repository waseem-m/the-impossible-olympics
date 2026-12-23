"""An explicitly supervised teaching extension, no exam examples and no PPO returns."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic, process_time

import mujoco
import numpy as np
import torch
from torch.nn import functional as F

from academy.export import fingerprint
from academy.projection import Students
from academy.train import sha
from actors import actor
from clinic import sight
from clinic.train import PARENTS, name
from extra_meet import CLASSROOM
from running import WALK_XML
import running

torch.set_num_threads(1)
METHODS = ("demo","query")
CONDITIONS = {m+"-"+v:(m,v) for v in sight.VIEWS for m in METHODS}
MARKS = (0,4,8,16,32)
ROWS = 8192
MINI = 256
STEPS = 224
MAX = 32


def mix(method, k):
    if method not in METHODS or not (1 <= k <= MAX):
        raise ValueError((method,k))
    return 1. if method=="demo" else max(0.,1.-.25*(k-1))


def rate(k):
    return .001-.0009*max(0.,(k-MAX/2)/(MAX/2))


def start(seed, k, serial):
    key = np.random.SeedSequence([882177,seed,k,serial]).generate_state(1)
    return 10_000_000+int(key[0])


def pupil(file, proof):
    native = torch.load(file,weights_only=True,map_location="cpu")
    assert fingerprint(native[k].numpy() for k in sight.KEYS)==proof["mean_sha256"]
    first = native[sight.FIRST]
    assert first.shape == (64,64)
    native[sight.FIRST] = F.pad(first,(0,sight.WIDTH-sight.BASE))
    return {k:native[k].requires_grad_(True) for k in sight.KEYS}


def export(weights, dest, k):
    torch.save({n:w.detach() for n,w in weights.items()},dest/f"{k}.pt")


def take(data, k):
    return data[(k-1)*ROWS:k*ROWS]


@torch.no_grad()
def collect(weights, mode, teacher, seed, k, share, x, y):
    assert len(x)==len(y)==ROWS
    choice = np.random.default_rng([82128, seed, k]).random(ROWS)<share
    episodes = falls = lines = hits = 0
    race = None
    for i in range(ROWS):
        if race is None or race.e.stop:
            race = sight.Track(start(seed,k,episodes),mode)
            episodes += 1
        obs,z = race.obs()
        x[i] = obs
        y[i] = teacher(z)
        if choice[i]:
            command = y[i]
        else:
            cmd = sight.policy(weights, torch.from_numpy(obs)[None])[0]
            command = cmd.clamp(-1,1).numpy()
        race.step(command)
        if race.e.stop or i==ROWS-1:
            falls += int(race.e.fallen)
            lines += int(race.e.x>=24.)
            hits += int(bool(race.e.hits))
    digest = sha256(y.tobytes()).hexdigest()
    assert np.isfinite(x).all() and np.isfinite(y).all() and abs(y).max()<=1.
    return [int(choice.sum()),episodes,falls,lines,hits,digest]


def indices(rng,k):
    recent = rng.integers((k-1)*ROWS,k*ROWS,size=(STEPS,MINI//2))
    aggregate = rng.integers(0,k*ROWS,size=(STEPS,MINI//2))
    return torch.from_numpy(np.hstack((recent,aggregate)))


def learn(weights,optim,x,y,rng,k):
    for group in optim.param_groups:
        group["lr"] = rate(k)
    batch = indices(rng,k)
    losses = []
    for i in batch:
        loss = F.mse_loss(sight.policy(weights,x.index_select(0,i)),y.index_select(0,i))
        optim.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(list(weights.values()),1.,error_if_nonfinite=True)
        optim.step()
        losses.append((loss.item(),norm.item()))
    assert np.isfinite(losses).all()
    return [*np.mean(losses,axis=0),sha256(batch.numpy().tobytes()).hexdigest()]


def files():
    return {k:sha(p) for k,p in {"adviser":Path(__file__), "sensor":Path(sight.__file__),
                                  "map":Path(running.__file__),"xml":WALK_XML}.items()}


def fit(job):
    root,source,parent,arm,marks = job
    folder = root/name(source,parent,arm)
    folder.mkdir(parents=True,exist_ok=False)
    tick,cpu = monotonic(),process_time()
    method,mode = CONDITIONS[arm]
    cfg = sight.visitor()
    assert sha(CLASSROOM/cfg["file"]) == cfg["sha256"]
    teacher = actor(CLASSROOM/cfg["file"])
    with Students(seed=parent) as students:
        path,proof = students.source(source,128)
        weights = pupil(path,proof)
    export(weights,folder,0)
    rng = np.random.default_rng([147889,parent])
    optim = torch.optim.Adam(weights.values(),lr=rate(1),eps=1e-5)
    x = torch.empty((marks[-1]*ROWS,sight.WIDTH))
    y = torch.empty((marks[-1]*ROWS,6))
    setup = dict(arm=arm,parent=parent,source=source,method=method,mode=mode,marks=marks,
                 inputs=sight.WIDTH,proof=proof,teacher=cfg["sha256"],hashes=files(),
                 torch=torch.__version__,numpy=np.__version__,mujoco=mujoco.__version__)
    (folder/"setup.json").write_text(json.dumps(setup,indent=2)+"\n")
    with (folder/"progress.csv").open("x") as f:
        log = csv.writer(f,lineterminator="\n")
        log.writerow("round seconds rate teacher_p teacher_actions starts falls arrivals hits "
                     "labels mse norm samples".split())
        for k in range(1,marks[-1]+1):
            share = mix(method,k)
            info = collect(weights,mode,teacher,parent,k,share,take(x,k).numpy(),take(y,k).numpy())
            loss = learn(weights,optim,x[:k*ROWS],y[:k*ROWS],rng,k)
            log.writerow([k,round(monotonic()-tick,3),rate(k),share,*info,*loss])
            f.flush()
            if k in marks:
                export(weights,folder,k)
                print(folder.name,k,info[0],info[1:5],round(loss[0],6),round(monotonic()-tick,1),flush=True)
    assert all(int(s["step"])==marks[-1]*STEPS for s in optim.state.values()) and len(optim.state)==6
    done = dict(steps=marks[-1]*ROWS,queries=marks[-1]*ROWS,optimizer=marks[-1]*STEPS,
                cpu=process_time()-cpu,seconds=monotonic()-tick,setup=sha(folder/"setup.json"),
                log=sha(folder/"progress.csv"),marks={m:sha(folder/f"{m}.pt") for m in marks})
    (folder/"complete.json").write_text(json.dumps(done,indent=2)+"\n")
    return folder.name,round(done["seconds"],1)


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--check",action="store_true")
    p.add_argument("--workers",type=int,default=2)
    a = p.parse_args()
    a.root.mkdir(parents=True,exist_ok=False)
    if a.check:
        jobs = [(a.root,"academy",3303,kind+"-preview",(0,1,2,5)) for kind in METHODS]
    else:
        jobs = [(a.root,"academy",s,arm,MARKS) for s in PARENTS for arm in CONDITIONS]
    with get_context("fork").Pool(a.workers) as pool:
        for ans in pool.imap_unordered(fit,jobs):
            print("complete",*ans,flush=True)
