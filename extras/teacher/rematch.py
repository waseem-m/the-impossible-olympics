"""Eight paired practice seeds. Retain all actors, including eight negative controls."""
from argparse import ArgumentParser
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from academy.analysis import save
from academy.train import sha
from teacher import relay as r,proximal as p,sprint_score as s

RULES = r.HERE/"REMATCH.md"
SEEDS = tuple(range(86426,86434))
KEYS = range(437004,437052)
PUBLIC = s.PUBLIC/"rematch"
CASES = tuple((a,m,k) for k in SEEDS for a,m,_ in s.MARKS)


def validate(proof):
    assert proof["sources"]==p.sources() and proof["guide"]==p.tensors_digest(r.weights("early").values())
    assert proof["before"]["actor"]==p.tensors_digest(r.weights(proof["init"]).values())
    assert not proof["stock"] and proof["setup"]==p.SETTINGS
    assert tuple(proof["coeff"])==p.MULTIPLIER[proof["method"]]
    assert proof["before"]["optimizer_steps"]==0 and proof["after"]["optimizer_steps"]==24*p.ROUNDS
    assert proof["steps"]==p.SIZE*p.ROUNDS and proof["guides"]==p.ROUNDS*24*512
    if (proof["init"],proof["method"])==("early","copy"):
        assert proof["before"]["actor"]==proof["after"]["actor"]


def manifest():
    return dict(source=sha(Path(__file__)),rules=sha(RULES),sources=p.sources(),seeds=list(SEEDS),
                cases=len(CASES),marks=list(s.METHODS),rounds=p.ROUNDS,steps=p.SIZE*p.ROUNDS)


def fit(dest,workers):
    dest.mkdir(parents=True,exist_ok=False)
    start = monotonic()
    (dest/"protocol.json").write_text(json.dumps(manifest(),indent=2)+"\n")
    with get_context("fork").Pool(workers) as pool:
        jobs = [(dest,a,m,k,p.ROUNDS,False) for a,m,k in CASES]
        for i,proof in enumerate(pool.imap(p.run,jobs),1):
            validate(proof)
            assert (proof["init"],proof["method"],proof["seed"])==CASES[i-1]
            print(i,len(jobs),proof["seed"],proof["init"],proof["method"],round(monotonic()-start,2),flush=True)


def tag(case):
    return "-".join(map(str,case))


def pack(root,dest):
    dest.mkdir(parents=True,exist_ok=False)
    assert r.read(root/"protocol.json")==manifest()
    proofs,curves,params = [],[],{}
    for case in CASES:
        label = tag(case)
        src = root/label
        proof = r.read(src/"receipt.json")
        validate(proof)
        assert case==(proof["init"],proof["method"],proof["seed"])
        assert proof["actor"]==sha(src/"student.npz") and proof["log"]==sha(src/"training.csv")
        steps = r.rows(src/"training.csv")
        assert len(steps)==p.ROUNDS and sum(proof["starts"])==int(steps[-1]["completed"])+p.LANES
        curves.extend(dict(run=label,**row) for row in steps)
        proofs.append(proof)
        with np.load(src/"student.npz",allow_pickle=False) as z:
            assert tuple(z.files)==r.ACTOR
            params.update({f"{label}/{i}":z[name] for i,name in enumerate(r.ACTOR)})
    with (dest/"students.npz").open("xb") as out:
        np.savez_compressed(out,**params)
    save(dest/"practice.csv",curves)
    receipt = dict(protocol=manifest(),archive=sha(dest/"students.npz"),curves=sha(dest/"practice.csv"),
                   decisions=sum(v["steps"] for v in proofs),examples=sum(v["guides"] for v in proofs),
                   cpu=sum(v["cpu"] for v in proofs),studies=proofs)
    (dest/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")


def load(dest):
    receipt = r.read(dest/"receipt.json")
    assert receipt["archive"]==sha(dest/"students.npz") and receipt["curves"]==sha(dest/"practice.csv")
    assert receipt["protocol"]==manifest() and len(CASES)==64
    assert receipt["decisions"]==len(CASES)*p.SIZE*p.ROUNDS==2097152
    assert receipt["examples"]==len(CASES)*p.ROUNDS*24*512
    rows = r.rows(dest/"practice.csv")
    assert len(rows)==p.ROUNDS*len(CASES)
    actors = {k:r.weights(k) for k in r.NAMES}
    with np.load(dest/"students.npz",allow_pickle=False) as z:
        assert len(z.files)==len(r.ACTOR)*len(CASES)
        for case,proof in zip(CASES,receipt["studies"],strict=True):
            validate(proof)
            assert case==(proof["init"],proof["method"],proof["seed"])
            label = tag(case)
            w = {name:torch.from_numpy(z[f"{label}/{i}"]) for i,name in enumerate(r.ACTOR)}
            assert proof["after"]["actor"]==p.tensors_digest(w.values())
            assert all(torch.isfinite(t).all() for t in w.values())
            actors[label] = w
            log = [v for v in rows if v["run"]==label]
            assert len(log)==p.ROUNDS
            for i,v in enumerate(log,1):
                assert int(v["rollout"])==i and int(v["steps"])==i*p.SIZE
                assert 0.<=float(v["saturation"])<=1. and float(v["kl"])>=0.
                assert np.isfinite([float(u) for k,u in v.items() if k not in ("run","stream")]).all()
    for seed in SEEDS:
        proof = [v for v in receipt["studies"] if v["seed"]==seed]
        assert len(proof)==8 and len({v["rng"] for v in proof})==len({v["before"]["critic"] for v in proof})==1
        for age in r.NAMES:
            first = {v["stream"] for v in rows if v["run"].startswith(age+"-") and
                     v["run"].endswith("-"+str(seed)) and int(v["rollout"])==1}
            assert len(first)==1
    assert len({v["before"]["critic"] for v in receipt["studies"]})==len(SEEDS)
    return actors


if __name__=="__main__":
    a = ArgumentParser()
    a.add_argument("action",choices=("train","pack","audit"))
    a.add_argument("--raw",type=Path)
    a.add_argument("--out",type=Path,default=PUBLIC)
    a.add_argument("--workers",type=int,default=2)
    args = a.parse_args()
    if args.action=="train":
        fit(args.raw,args.workers)
    else:
        if args.action=="pack":
            pack(args.raw,args.out)
        print(len(load(args.out)),"actors checked")
