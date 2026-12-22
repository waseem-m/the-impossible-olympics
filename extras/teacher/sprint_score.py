"""Audit two-age self-teaching without grade-based model selection."""
from argparse import ArgumentParser
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time,monotonic

import numpy as np
import torch

from academy.analysis import save
from academy.export import fingerprint
from academy.train import sha
from teacher import proximal as p,relay as r

PUBLIC = r.HERE/"evidence"
MARKS = tuple((a,m,f"{a}-{m}") for a in r.NAMES for m in p.METHODS)
METHODS = (*r.NAMES,*(k for _,_,k in MARKS))


def same(path,rows):
    with TemporaryDirectory() as tmp:
        file = Path(tmp)/"check.csv"
        save(file,rows)
        assert file.read_bytes()==path.read_bytes(),path.name


def check_training(source,raw=False):
    proof = r.read(source/"receipt.json")
    assert proof["source"]==sha(Path(r.__file__)) and proof["rules"]==sha(r.HERE/"SPRINT.md")
    assert proof["engine"]==r.DEPENDENCIES and proof["archive"]==sha(r.LIBRARY/"ages.json")
    assert not proof["quick"] and proof["training"]==sha(source/"training.csv")
    rows = r.rows(source/"training.csv")
    menu = [(t,k,m) for t in r.TASKS for k in r.TRAIN for m in r.LABELS]
    assert proof["n"]==len(rows)==len(menu)
    assert proof["steps"]==sum(int(z["steps"]) for z in rows)
    assert proof["additional_reference"]==int(rows[0]["steps"])
    for row,(task,k,name) in zip(rows,menu,strict=True):
        assert (row["skill"],int(row["key"]),row["method"])==(task,k,name)
        ok = int(row["success"])
        assert ok==bool(row["finish"])==(row["status"]=="pass")==bool(row["sweep"])
        if name in r.CUES:
            assert int(row["matching_actions"])==min(int(row["steps"]),r.CUES[name][1])
        if raw:
            path = source/f"raw/{task}-{k}-{name}.npz"
            assert sha(path)==row["archive"]
            with np.load(path,allow_pickle=False) as z:
                q,x,u = z["q"],z["x"],z["u"]
            assert r.digest(q)==row["trace"] and r.digest(u)==row["actions"]
            assert len(q)==int(row["stop"])+1 and x.shape==(int(row["steps"]),413)
            assert len(x)==len(u) and np.isfinite(x).all()
            for n in (0,len(x)//2,len(x)-1):
                np.testing.assert_array_equal(r.decision(name,x[n]),u[n])
    same(source/"summary.csv",r.summarize(rows))
    return rows


def archive(folder):
    """Keep mean and spread, learner diagnostics and receipts. Omit critic and trajectories."""
    pilots,curves,params = [],[],{}
    for start,method,label in MARKS:
        path = folder/f"{label}-{p.SEED}"
        proof = r.read(path/"receipt.json")
        assert (proof["method"],proof["init"],proof["seed"])==(method,start,p.SEED)
        assert not proof["stock"] and proof["sources"]==p.sources()
        assert proof["coeff"]==list(p.MULTIPLIER[method]) and proof["setup"]==p.SETTINGS
        assert proof["before"]["actor"]==p.tensors_digest(r.weights(start).values())
        assert proof["guide"]==p.tensors_digest(r.weights("early").values())
        assert proof["before"]["optimizer_steps"]==0 and proof["after"]["optimizer_steps"]==24*p.ROUNDS
        assert proof["steps"]==p.SIZE*p.ROUNDS and proof["guides"]==p.ROUNDS*24*512
        assert proof["log"]==sha(path/"training.csv") and proof["actor"]==sha(path/"student.npz")
        steps = r.rows(path/"training.csv")
        assert len(steps)==p.ROUNDS and sum(proof["starts"])==int(steps[-1]["completed"])+p.LANES
        for i,row in enumerate(steps,1):
            assert int(row["rollout"])==i and int(row["steps"])==i*p.SIZE
            assert np.isfinite([float(x) for k,x in row.items() if k!="stream"]).all()
            assert 0.<=float(row["saturation"])<=1. and float(row["kl"])>=0.
            curves.append(dict(method=label,**row))
        pilots.append(proof)
        with np.load(path/"student.npz",allow_pickle=False) as z:
            assert tuple(z.files)==r.ACTOR
            states = [z[k] for k in r.ACTOR]
            assert fingerprint(states)==proof["after"]["actor"]
            assert all(np.isfinite(x).all() for x in states)
            params.update({f"{label}/{i}":v for i,v in enumerate(states)})
    assert len({z["rng"] for z in pilots})==len({z["before"]["critic"] for z in pilots})==1
    for start in r.NAMES:
        assert len({z["stream"] for z in curves if z["method"].startswith(start+"-")
                    and int(z["rollout"])==1})==1
    return pilots,curves,params


def load(folder):
    details = r.read(folder/"students.json")
    assert details["archive"]==sha(folder/"students.npz") and details["curves"]==sha(folder/"learning.csv")
    assert len(details["studies"])==len(MARKS)
    actors = {k:r.weights(k) for k in r.NAMES}
    with np.load(folder/"students.npz",allow_pickle=False) as z:
        for (a,m,label),proof in zip(MARKS,details["studies"],strict=True):
            assert (a,m)==(proof["init"],proof["method"]) and proof["sources"]==p.sources()
            assert proof["setup"]==p.SETTINGS and proof["steps"]==p.ROUNDS*p.SIZE
            w = {k:torch.from_numpy(z[f"{label}/{i}"]) for i,k in enumerate(r.ACTOR)}
            assert proof["after"]["actor"]==p.tensors_digest(w.values())
            actors[label]=w
    for k,w in actors["early"].items():
        assert torch.equal(w,actors["early-copy"][k])
    return actors


def grade_one(job):
    folder,name,task,key = job
    t = process_time()
    params = load(folder)[name]
    row,(q,_,_) = r.race(key,task,lambda x:r.motor(params,x))
    return dict(method=name,**row,origin=r.digest(q[:1])),process_time()-t


def validate(folder,quick=False):
    receipt = r.read(folder/"receipt.json")
    assert receipt["code"]==sha(Path(__file__)) and receipt["quick"]==quick
    assert all(sha(folder/k)==v for k,v in receipt["files"].items())
    load(folder)
    parity = r.read(folder/"parity.json")
    a,b = parity["proofs"]
    for k in ("guide","before","after","rng","steps","starts","sources"):
        assert a[k]==b[k]
    assert a["sources"]==p.sources()
    tests = r.CHECK[:1] if quick else r.CHECK
    pairs = r.rows(folder/"exam.csv")
    assert len(pairs)==receipt["n"]==len(tests)*len(r.TASKS)*len(METHODS)
    assert sum(int(t["steps"]) for t in pairs)==receipt["steps"]
    expected = [(task,k,m) for task in r.TASKS for k in tests for m in METHODS]
    reference = {}
    for row,(task,k,name) in zip(pairs,expected,strict=True):
        assert (row["skill"],int(row["key"]),row["method"])==(task,k,name)
        assert int(row["success"])==bool(row["finish"])==bool(row["sweep"])==(row["status"]=="pass")
        if name=="early":
            reference[task,k] = row
        assert row["origin"]==reference[task,k]["origin"]
        if name=="early-copy":
            assert dict(row,method="early")==reference[task,k]
    for name in r.NAMES:
        same(folder/f"against-{name}.csv",r.summarize(pairs,METHODS,ref=name,oracle=False))


def grade(root,dest,workers,quick):
    begin = monotonic()
    studies,curves,params = archive(root/"proximal")
    dest.mkdir(parents=True,exist_ok=False)
    (dest/"parity.json").write_bytes((root/"proximal-test/parity.json").read_bytes())
    with (dest/"students.npz").open("xb") as f:
        np.savez_compressed(f,**params)
    save(dest/"learning.csv",curves)
    details = dict(archive=sha(dest/"students.npz"),curves=sha(dest/"learning.csv"),studies=studies)
    (dest/"students.json").write_text(json.dumps(details,indent=2)+"\n")
    tests = r.CHECK[:1] if quick else r.CHECK
    jobs = [(dest,t,subject,k) for subject in r.TASKS for k in tests for t in METHODS]
    results,cpu = [],0.
    with get_context("fork").Pool(workers) as pool:
        for i,(row,elapsed) in enumerate(pool.imap(grade_one,jobs),1):
            cpu += elapsed
            results.append(row)
            if i%40==0 or i==len(jobs):
                print(i,len(jobs),round(monotonic()-begin,2),flush=True)
    save(dest/"exam.csv",results)
    for name in r.NAMES:
        save(dest/f"against-{name}.csv",r.summarize(results,METHODS,ref=name,oracle=False))
    receipt = dict(n=len(results),steps=sum(z["steps"] for z in results),cpu=cpu,quick=quick,
                   seconds=monotonic()-begin,code=sha(Path(__file__)),
                   files={k.name:sha(k) for k in sorted(dest.iterdir())})
    (dest/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    validate(dest,quick)


if __name__=="__main__":
    a = ArgumentParser()
    a.add_argument("folder",type=Path)
    a.add_argument("--grade",metavar="RAW",type=Path)
    a.add_argument("--relay",action="store_true")
    a.add_argument("--raw",action="store_true")
    a.add_argument("--quick",action="store_true")
    a.add_argument("--workers",type=int,default=2)
    args = a.parse_args()
    if args.grade:
        grade(args.grade,args.folder,args.workers,args.quick)
    if args.relay:
        check_training(args.folder,args.raw)
    else:
        validate(args.folder,args.quick)
