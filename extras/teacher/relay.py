"""Share two ages of one specialist. Counterfactual branches run in independent MuJoCo resets."""
from argparse import ArgumentParser
import csv
from functools import lru_cache
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sys
from time import monotonic,process_time

import numpy as np
import torch
from torch.nn import functional as F

from academy.analysis import save
from academy.environment import Lesson
from academy.exam import adjudicate
from academy.examine import safety
from academy.export import KEYS
from academy.projection import digest
from academy.train import sha
from academy.umpire import rebuild
from actors import actor
from extra_meet import CLASSROOM, manifest
from running import WALK_XML
from walk import SCALE, CENTRE

HERE = Path(__file__).parent
LIBRARY = HERE/"evidence/spring"
EXTRAS = HERE.parent
CLINIC = Path(os.environ.get("OLYMPICS_CLINIC_EXTRAS",EXTRAS)).resolve()
DEPENDENCIES = {
    "clinic/visitors.py":"e455f5af404c78091a6c58cdbc8c27e17d06e7d72574281a7f75578047eecf69",
    "academy/environment.py":"f5aca84975c2a17cd387f94ee5c972fd67f945c6fc829324e2265a8b558fca15",
    "academy/exam.py":"800e404a5a54ed6301a36ff8478343ebd7b1da3b9f2b402e2bc3e4c96c7e6d11",
    "academy/umpire.py":"f26d881d5a6c41ba7c97802eecd434212b1954a3367d40e5c81f8454554c1a6a",
    "academy/examine.py":"b06b4a32d8fd6e0ad85ed5172b60423ad5224c56773804a043b7dd5696ef979a",
    "live/actors.py":"bfe0a4c481e33df4262b3ec628fc602d8c1a9558ef486448c39a948b8523da44",
    "running.py":"41c88169ec2e36cd8da4fc86e8ca58ef6f33e12c4a80c3d40e0b715f078ed17e",
}
if not (CLINIC/"clinic/visitors.py").exists():
    raise FileNotFoundError("Set OLYMPICS_CLINIC_EXTRAS to the hurdle-clinic branch's extras directory.")
for dep,stamp in DEPENDENCIES.items():
    assert sha(CLINIC/dep)==stamp,dep
    if not dep.startswith("clinic/"):
        assert sha(EXTRAS/dep)==stamp,dep
if str(CLINIC) not in sys.path:
    sys.path.append(str(CLINIC))
from clinic import visitors
assert Path(visitors.__file__).parent.parent==CLINIC

NAMES = {"early":1280,"late":1792}
ACTOR = (*KEYS,"log_std")
TASKS = ("race","tour")
TRAIN = range(107000000,107000024)
CHECK = range(433002,433026)
CLICKS = (250,500,688)  # First 8 ms boundaries at or after 2, 4, 5.5 s
MIX = {"quarter":.25,"half":.50,"three":.75}
CUES = {f"{first}-{tick}":(first,tick) for first in NAMES for tick in CLICKS}
LABELS = (*NAMES,*MIX,*CUES)
torch.set_num_threads(1)
assert CENTRE[17]==0 and SCALE[17]==1


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


@lru_cache(None)
def card():
    spec = manifest()["runners"]["walkRace"]
    assert spec["name"]=="Spring" and sha(CLASSROOM/spec["file"])==spec["sha256"]
    return spec


def export(src,dest):
    source = src/"results/cadence/long"
    assert read(source/"config.json")["cfg"]==card()["cfg"]
    assert sha(source/"1280.pt")==card()["sha256"]
    assert sha(source/"1792.pt")=="35556b5cae5819d4b8948e10af5589ea21e34141a2eb5d41faabf194e9351641"
    dest.mkdir(parents=True,exist_ok=False)
    items,archive = {},{}
    for label,age in NAMES.items():
        path = source/f"{age}.pt"
        w = torch.load(path,weights_only=True,map_location="cpu")
        items[label] = dict(round=age,steps=8650752+4096*age,original=sha(path))
        for j,key in enumerate(ACTOR):
            assert torch.isfinite(w[key]).all()
            archive[f"{label}/{j}"] = w[key].numpy()
    with (dest/"actors.npz").open("xb") as f:
        np.savez_compressed(f,**archive)
    receipt = dict(ages=items,keys=ACTOR,library=sha(dest/"actors.npz"),body=sha(WALK_XML))
    (dest/"ages.json").write_text(json.dumps(receipt,indent=2)+"\n")


@lru_cache(None)
def weights(label,src=LIBRARY):
    doc = read(src/"ages.json")
    assert doc["ages"][label]["round"]==NAMES[label]
    assert sha(src/"actors.npz")==doc["library"] and doc["body"]==sha(WALK_XML)
    assert tuple(doc["keys"])==ACTOR
    with np.load(src/"actors.npz",allow_pickle=False) as z:
        data = {name:torch.from_numpy(z[f"{label}/{i}"]) for i,name in enumerate(ACTOR)}
    assert [tuple(w.shape) for w in data.values()]==[(64,413),(64,),(64,64),(64,),(6,64),(6,),(6,)]
    return data


def raw(w,x):
    for i in (0,2,4):
        x = F.linear(x,w[KEYS[i]],w[KEYS[i+1]])
        if i<4:
            x = x.tanh()
    return x


def motor(w,obs):
    return raw(w,torch.from_numpy(obs)[None])[0].clamp(-1.,1.).numpy()


def decision(label,x):
    if label in NAMES:
        return motor(weights(label),x)
    if label in MIX:
        alpha = MIX[label]
        u = motor(weights("early"),x)
        v = motor(weights("late"),x)
        return (1.-alpha)*u+alpha*v
    first,tick = CUES[label]
    second = "late" if first=="early" else "early"
    # Compare to the halfway point between consecutive sensor readings.
    name = first if float(x[17])>1.-(tick-.5)/1500. else second
    return motor(weights(name),x)


def race(key,task,act,record=False,audit=True):
    assert task in TASKS
    e = Lesson(record=True,version=2)
    e.begin(task,key)
    r = visitors.sensor(e,card()["cfg"],12)
    states,actions = [],[]
    while not e.stop:
        x = r.obs()
        assert x.shape==(413,) and x[17]==np.float32(max(.5,1.-e.t/1500.))
        u = act(x)
        assert u.shape==(6,) and u.dtype==np.float32 and np.max(abs(u))<=1.
        if record:
            states.append(x)
        actions.append(u)
        visitors.move(e,r,u)
    result,bars = adjudicate(e)
    q = e.trace[:result["stop"]+1].copy()
    assert np.isfinite(q).all() and len(actions)==e.t
    if audit:
        native = rebuild(e,q)
        assert [(b["jump"],b["hit"]>=0) for b in bars]==[(b["jump"],b["hit"]>=0) for b in native]
    margin,mm = safety(e,q,bars) if result["success"] else ("","")
    commands = np.asarray(actions)
    row = dict(**result,steps=e.t,sweep=margin,mm=mm,trace=digest(q),actions=digest(commands))
    return row,(q,np.asarray(states),commands)


def collect(job):
    directory,task,key = job
    start = process_time()
    records = []
    base = {}
    for k in LABELS:
        row,(q,x,y) = race(key,task,lambda z:decision(k,z),record=True)
        assert len(x)==len(y)==row["steps"] and digest(y)==row["actions"]
        if k in NAMES:
            base[k] = q,x,y
        count = 0
        if k in CUES:
            source,tick = CUES[k]
            q0,x0,y0 = base[source]
            count = min(tick,len(y0))
            np.testing.assert_array_equal(q[:4*count+1],q0[:4*count+1])
            np.testing.assert_array_equal(x[:count],x0[:count])
            np.testing.assert_array_equal(y[:count],y0[:count])
        np.testing.assert_array_equal(q[0],base["early"][0][0])
        if k=="early" and key==TRAIN.start and task=="race":
            reference = actor(CLASSROOM/card()["file"])
            np.testing.assert_array_equal(np.stack([reference(state) for state in x]),y)
            original,_ = visitors.integrate(card(),key)
            assert all(original[field]==row[field] for field in ("trace","actions","success","prefix","stop"))
        point = directory/f"{task}-{key}-{k}.npz"
        with point.open("xb") as f:
            np.savez(f,x=x,u=y,q=q)
        records.append(dict(method=k,**row,matching_actions=count,archive=sha(point)))
    return records,process_time()-start


def rank(r):
    """Fastest legal time. Return a tied sentinel for every disqualification."""
    return int(r["stop"]) if int(r["success"]) else 6001


def summarize(rows,ages=LABELS,ref="early",oracle=True):
    summary = []
    for task in TASKS:
        scores = {k:[r for r in rows if r["skill"]==task and r["method"]==k] for k in ages}
        source = scores[ref]
        assert all([r["key"] for r in a]==[r["key"] for r in source] for a in scores.values())
        assert len({r["key"] for r in source})==len(source)
        if oracle:
            scores["oracle"] = [min(d,key=rank) for d in zip(*scores.values(),strict=True)]
        for method,block in scores.items():
            ok = [rank(r)*.002 for r in block if int(r["success"])]
            same = [rank(r)-rank(other) for r,other in zip(block,source,strict=True)]
            dq = sum(rank(r)==rank(other)==6001 for r,other in zip(block,source,strict=True))
            wins,losses = sum(i<0 for i in same),sum(i>0 for i in same)
            summary.append(dict(task=task,method=method,n=len(block),passes=len(ok),
                                legal_s=np.mean(ok) if ok else None,
                                prefix=np.mean([int(r["prefix"]) for r in block]),
                                hit=sum(int(r["hit"])>=0 for r in block),
                                fall=sum(int(r["fall"])>=0 for r in block),
                                wins=wins,losses=losses,ties=same.count(0)-dq,both_failed=dq,
                                net=(wins-losses)/len(block)))
    return summary


def screen(dest,workers,quick):
    dest.mkdir(parents=True,exist_ok=False)
    raw = dest/"raw"
    raw.mkdir()
    jobs = [(raw,t,k) for t in TASKS for k in (TRAIN[:1] if quick else TRAIN)]
    start = monotonic()
    total,cpu = [],0.
    with get_context("fork").Pool(workers) as pool:
        for i,(rows,used) in enumerate(pool.imap(collect,jobs),1):
            total.extend(rows)
            cpu += used
            if i%4==0 or i==len(jobs):
                print(i,len(jobs),round(monotonic()-start,1),flush=True)
    save(dest/"training.csv",total)
    save(dest/"summary.csv",summarize(total))
    proof = dict(archive=sha(LIBRARY/"ages.json"),source=sha(Path(__file__)),engine=DEPENDENCIES,
                 rules=sha(HERE/"SPRINT.md"),n=len(total),steps=sum(r["steps"] for r in total),
                 additional_reference=total[0]["steps"],training=sha(dest/"training.csv"),
                 seconds=monotonic()-start,cpu=cpu,workers=workers,quick=quick)
    (dest/"receipt.json").write_text(json.dumps(proof,indent=2)+"\n")


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("dest",type=Path)
    p.add_argument("--export",type=Path)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--quick",action="store_true")
    a = p.parse_args()
    if a.export:
        export(a.export,LIBRARY)
    screen(a.dest,a.workers,a.quick)
