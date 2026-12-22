"""New training trajectories from one student's own career, with checkpoint and motion proofs."""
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

from academy import timetable
from academy.analysis import save
from academy.bell import Lane
from academy.environment import HOME
from academy.exam import trial
from academy.export import fingerprint, params
from academy.train import sha
from actors import actor
from running import WALK_XML

TYPES = ("academy","revisit")
SEEDS = (3301,3302)
AGES = tuple(range(64,129,8))
KEYS = range(105000000,105000024)
TASKS = ("stand","recover","run")
torch.set_num_threads(1)


def lineages(strategy):
    if strategy not in TYPES:
        raise ValueError(strategy)
    end = timetable.ends(timetable.PREP if strategy=="academy" else timetable.GRAD)
    return [(t,end[t]) for t in TASKS]+[("race",u) for u in AGES]


def source(root,arm,s,u):
    folder = root/f"confirm/{arm}-{s}"
    original = json.loads((folder/"setup.json").read_text())
    assert original["options"]["version"]==2 and original["settings"]["seed"]==s
    assert original["order"]==timetable.schedule(arm,384,s)
    assert all(sha(HOME/file)==h for file,h in original["source"].items())
    assert sha(WALK_XML)==original["xml"]
    with (HOME/"evidence/confirm-ledger.csv").open() as f:
        row, = [r for r in csv.DictReader(f) if r["arm"]==arm and int(r["seed"])==s]
    assert row["initial"]==original["initial"]==sha(folder/"0.pt")
    assert row["final"]==sha(folder/"384.pt")
    hashes = json.loads((root/f"confirm-exams/{s}.json").read_text())
    path = folder/f"{3*u}.pt"
    assert sha(path)==hashes[str(path.relative_to(root))]
    return path


def highlights(position,bars):
    # Include the motor command spanning the stable-landing check. Nothing later.
    y = np.zeros(len(position),dtype=np.uint8)
    for b in bars:
        if not b["jump"]:
            break
        assert b["check"]>0
        k = np.flatnonzero(position>=float(b["x"])-2.4)
        assert len(k)
        stop = (int(b["check"])+3)//4
        assert 0<=k[0]<stop<=len(position)
        y[k[0]:stop] |= 1<<(b["bar"]-1)
    return y


def record(path,task,key,check=False):
    seen = []
    actions = []
    policy = actor(path)

    def capture(obs):
        u = policy(obs)
        seen.append(obs.copy())
        actions.append(u)
        return u

    lane = Lane(capture,key)
    if task!="race":
        lane.obs = lane.body.begin(task,key)
        lane.clock = lane.body.limit//125
    while not lane.result:
        lane.act()
    x,u = np.stack(seen),np.stack(actions)
    q = lane.poses
    assert x.shape==(len(u),64) and u.shape==(lane.body.t,6) and len(q)==lane.stop+1
    assert np.isfinite(x).all() and np.max(abs(u))<=1.
    assert (x[:,18]==int(task in ("stand","recover"))).all()
    pos = q[:-1:4,0].copy()
    assert len(pos)==len(x)
    cut = highlights(pos,lane.bars)
    if check:
        # Authenticate both the raw command stream and the terminal verdict.
        row,bs,e = trial(path,task,key)
        assert row==lane.result and bs==lane.bars
        np.testing.assert_array_equal(q,e.trace[:row["stop"]+1])
        np.testing.assert_array_equal(lane.actions[:len(u)],u)
        import academy.exam as exam
        previous = exam.actor
        replay = []
        def copy(file):
            ref = previous(file)
            def step(obs):
                r = ref(obs)
                replay.append(r)
                return r
            return step
        try:
            exam.actor = copy
            trial(path,task,key)
        finally:
            exam.actor = previous
        np.testing.assert_array_equal(u,np.stack(replay[:len(u)]))
    return dict(**lane.result,actions=len(x),clips=int((cut>0).sum()),
                poses=sha256(q.tobytes()).hexdigest(),motors=sha256(u.tobytes()).hexdigest()), (x,u,pos,cut)


def one(job):
    root,out,arm,s,skill,u,keys = job
    start,cpu = monotonic(),process_time()
    w = source(root,arm,s,u)
    parts = [record(w,skill,k,k==keys[0]) for k in keys]
    results, arrays = zip(*parts)
    file = out/f"{arm}-{s}-{skill}-{u}.npz"
    x,y,pos,seg = [np.concatenate(l) for l in zip(*arrays)]
    ids = np.repeat(np.arange(len(keys)),[r["actions"] for r in results])
    assert len(x)==len(y)==len(seg)==len(ids)
    with file.open("xb") as f:
        np.savez_compressed(f,obs=x,act=y,position=pos,clip=seg,episode=ids,
                            legal=np.array([r["success"] for r in results],bool)[ids])
    meta = dict(arm=arm,seed=s,skill=skill,unit=u)
    total = dict(**meta,calls=len(x),passes=sum(int(r["success"]) for r in results),
                 prefix=sum(r["prefix"] for r in results),contacts=sum(r["hit"]>=0 for r in results),
                 clip_calls=int((seg>0).sum()),valid_calls=sum(r["actions"]*r["success"] for r in results),
                 file=file.name,source=sha(w),mean=fingerprint(params(w,"p").values()),data=sha(file),
                 seconds=monotonic()-start,cpu=process_time()-cpu)
    print(arm,s,skill,u,"passes",total["passes"],"bars",total["prefix"],"steps",len(x),flush=True)
    return total,[dict(arm=arm,seed=s,unit=u,**r) for r in results]


def preferred(rows):
    return min((r for r in rows if r["skill"]=="race"),
               key=lambda r:(-int(r["passes"]),-int(r["prefix"]),int(r["contacts"]),int(r["unit"])))


def run(root,dest,seeds,keys,workers):
    jobs = [(root,dest,a,s,t,u,keys) for s in seeds for a in TYPES for t,u in lineages(a)]
    dest.mkdir(parents=True,exist_ok=False)
    with get_context("fork").Pool(workers) as pool:
        data = list(pool.imap(one,jobs))
    totals = [r[0] for r in data]
    save(dest/"timelines.csv",totals)
    save(dest/"starts.csv",[r for _,rs in data for r in rs])
    save(dest/"selected.csv",[preferred([r for r in totals if r["arm"]==a and r["seed"]==s])
                              for s in seeds for a in TYPES])
    lock = dict(seeds=seeds,keys=list(keys),tasks=TYPES,program=sha(Path(__file__)),
                inputs={f.name:sha(f) for f in sorted(dest.glob("*.csv"))},
                numpy=np.__version__,torch=torch.__version__,mujoco=mujoco.__version__)
    (dest/"receipt.json").write_text(json.dumps(lock,indent=2)+"\n")


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--quick",action="store_true")
    args = p.parse_args()
    run(args.source,args.dest,(3303,) if args.quick else SEEDS,
        range(105003000,105003002) if args.quick else KEYS,args.workers)
