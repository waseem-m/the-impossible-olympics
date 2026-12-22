"""Acquire corrective self-labels on student states. Each job owns its parent and its replay."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic,process_time

import numpy as np
import torch
from torch.nn import functional as F
from academy.analysis import save
from academy.bell import Lane
from academy.export import outputs
from academy.train import sha
from teacher import distil as d,examine as g

DATA = d.MODULE/"evidence/highlights"
ARCH = ("shared","readout","conditional")
STYLE = ("paths","questions")
BLOCK = (("race",2048),("stand",1024),("recover",1024))
ROUNDS = 8
BATCHES = 128
COUNT = 4096
torch.set_num_threads(1)


def checksum(parts):
    return sha256(b"".join(x.tobytes() for x in parts)).hexdigest()


def offset(seed,round_idx,task_index,part):
    # Every rate and route sees the same first episode of its task in that round.
    return 106000000+int(np.random.SeedSequence([31855,seed,round_idx,task_index,part]).generate_state(1)[0])


def use_still(obs):
    return (obs[...,18]>.5)&(obs[...,20]<.5)


def extract(folder):
    manifest,_ = g.restore(DATA,folder)
    groups = {}
    for r in manifest:
        if r["method"] in ("stand","recover","run","graduation","rollback","school") and int(r["age"])!=256:
            groups.setdefault((int(r["seed"]),r["arm"]),{})[r["method"]] = folder/(r["digest"]+".pt")
    for item in groups.values():
        assert set(item)=={"stand","recover","run","graduation","rollback","school"}
    return groups


def predictions(w,x):
    for i in (0,2):
        x = F.linear(x,w[i],w[i+1]).tanh()
    return F.linear(x,w[4],w[5])


def heads(arch,w,base):
    # A conditional student stores one additional affine layer. Hidden parameters are shared.
    if arch=="conditional":
        assert all(torch.equal(v,t) for v,t in zip(base[:4],w[:4]))
        return base,w
    return w,w


@torch.no_grad()
def collect(guide,working,kind,seed,round_idx):
    block = np.empty((COUNT,70),np.float32)
    used = np.empty((COUNT,6),np.float32)
    calls = 0
    teach = round_idx==1 or kind=="paths"
    episodes = []
    for order,(task,size) in enumerate(BLOCK):
        lane = None
        n = 0
        teacher = guide["rollback" if task=="race" else task]
        def answer(z):
            nonlocal calls
            assert bool(use_still(z))==(task!="race")
            y = outputs(teacher,z)
            block[calls,:64] = z
            block[calls,64:] = y
            if teach:
                u = y
            else:
                u = outputs(working[int(use_still(z))],z)
            if task=="race" and not teach and working[0] is guide["rollback"]:
                np.testing.assert_array_equal(u,y)
            used[calls] = u
            calls += 1
            return u
        for j in range(size):
            if lane is None or lane.result:
                key = offset(seed,round_idx,order,n)
                n += 1
                lane = Lane(answer,key)
                if task!="race":
                    lane.obs = lane.body.begin(task,key)
                    lane.clock = lane.body.limit//125
            lane.act()
        episodes.append(n)
    assert calls==COUNT
    assert np.isfinite(block).all() and np.max(abs(block[:,64:]))<=1.
    return torch.from_numpy(block),dict(teacher_moves=COUNT if teach else 0,queries=COUNT,
                                       episodes=sum(episodes),changed=int((block[:,64:]!=used).any(axis=1).sum()),
                                       inputs=checksum([block[:,:64]]),labels=checksum([block[:,64:]]),
                                       actions=checksum([used]))


def sample(seed,k,steps=BATCHES):
    gen = np.random.default_rng([23715,seed,k])
    parts = []
    for recent in (True,False):
        begin = 0
        for _,size in BLOCK:
            shape = (steps,size//32)
            which = k-1 if recent else gen.integers(k,size=shape)
            parts.append(which*COUNT+begin+gen.integers(size,size=shape))
            begin += size
    arr = np.hstack(parts)
    assert arr.shape==(steps,256)
    return torch.from_numpy(arr)


def optimize(w,base,arch,optim,data,batches):
    values = []
    for ids in batches:
        rows = data.index_select(0,ids)
        z,y = rows[:,:64],rows[:,64:]
        raw = predictions(w,z)
        if arch=="conditional":
            old = predictions(base,z)
            raw = torch.where(use_still(z)[:,None],raw,old)
        loss = d.discrepancy(raw[None],y[None])[0]
        optim.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(w,1.,error_if_nonfinite=True)
        optim.step()
        values.append([float(loss.detach()),float(norm)])
    assert np.isfinite(values).all()
    return np.mean(values,0).tolist()


def fit(job):
    dest,seed,arm,sources,kind,arch,rounds = job
    start,cpu = monotonic(),process_time()
    directory = dest/f"{arm}-{seed}-{kind}-{arch}"
    directory.mkdir(parents=True,exist_ok=False)
    guides = {task:d.means(path) for task,path in sources.items()}
    base = guides["rollback"]
    w = [v.clone().requires_grad_(arch=="shared" or j>=4) for j,v in enumerate(base)]
    rate = .0002 if arch=="shared" else .001
    opt = torch.optim.Adam([v for v in w if v.requires_grad],lr=rate,eps=1e-5)
    tape = torch.empty((rounds*COUNT,70))
    metrics = []
    for k in range(1,rounds+1):
        working = heads(arch,w,base)
        chunk,record = collect(guides,working,kind,seed,k)
        tape[(k-1)*COUNT:k*COUNT] = chunk
        batch = sample(seed,k)
        loss,gradient = optimize(w,base,arch,opt,tape[:k*COUNT],batch)
        metrics.append(dict(round=k,**record,loss=loss,gradient=gradient,batches=checksum([batch.numpy()])))
    assert all(int(v["step"])==rounds*BATCHES for v in opt.state.values())
    save(directory/"progress.csv",metrics)
    active,still = heads(arch,w,base)
    params = list(w) if arch!="conditional" else [*base,*still[4:]]
    with (directory/"mean.npz").open("xb") as f:
        np.savez_compressed(f,**{f"p{i}":p.detach().numpy() for i,p in enumerate(params)})
    details = dict(seed=seed,arm=arm,collection=kind,fit=arch,rounds=rounds,rate=rate,rows=rounds*COUNT,
                   updates=BATCHES*rounds,presentations=BATCHES*rounds*256,trainable=sum(x.numel() for x in w if x.requires_grad),
                   stored=sum(x.numel() for x in params),initial=d.identity(base),moving=d.identity(active),still=d.identity(still),
                   guide={k:d.identity(v) for k,v in guides.items()},file=sha(directory/"mean.npz"),
                   log=sha(directory/"progress.csv"),code=sha(Path(__file__)),rules=sha(d.MODULE/"QUERIES.md"),
                   torch=torch.__version__,cpu=process_time()-cpu,seconds=monotonic()-start)
    if arch=="conditional":
        assert details["moving"]==details["initial"]
    (directory/"receipt.json").write_text(json.dumps(details,indent=2)+"\n")
    return directory.name,round(details["seconds"],3),round(loss,6)


def run(dest,workers,quick):
    dest.mkdir(parents=True,exist_ok=False)
    with TemporaryDirectory() as temp:
        groups = extract(Path(temp))
        jobs = [(dest,s,a,sources,kind,arch,2 if quick else ROUNDS)
                for (s,a),sources in groups.items() if not quick or (s,a)==(3301,"revisit")
                for kind in STYLE for arch in ARCH]
        with get_context("fork").Pool(workers) as pool:
            for item in pool.imap_unordered(fit,jobs):
                print(*item,flush=True)


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("dest",type=Path)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--quick",action="store_true")
    args = p.parse_args()
    run(args.dest,args.workers,args.quick)
