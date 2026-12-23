"""Replay the compact motor networks in the original Academy, including failed attempts."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import torch

from academy.analysis import save
from academy.exam import trial
from academy.examine import safety
from academy.export import KEYS,SHAPES,fingerprint
from academy.train import sha
from academy.umpire import rebuild
from teacher import distil as d

RACE = range(431000,431032)
RECALL = range(431100,431116)


def restore(folder,dest):
    meta = json.loads((folder/"receipt.json").read_text())
    for k,h in meta["files"].items():
        assert sha(folder/k)==h
    assert meta["source"]==sha(Path(d.__file__)) and meta["protocol"]==sha(d.MODULE/"HIGHLIGHTS.md")
    rows = d.rows(folder/"manifest.csv")
    assert len(rows)==len({r["key"] for r in rows})==meta["policies"]
    fits = d.rows(folder/"fits.csv")
    assert len(fits)==meta["fits"]
    assert sum(int(r["samples"]) for r in fits)==meta["supervised_rows"]
    with np.load(folder/"training.npz",allow_pickle=False) as z:
        for k in ("loss","grad"):
            assert np.isfinite(z[k]).all() and z[k].shape==(meta["marks"][-1],len(fits))
    with np.load(folder/"policies.npz",allow_pickle=False) as z:
        assert len(z.files)==len(rows)*len(KEYS)
        for r in rows:
            tensors = [z[f'{r["key"]}/{j}'] for j in range(len(KEYS))]
            assert fingerprint(tensors)==r["digest"]
            assert all(tuple(x.shape)==shape and np.isfinite(x).all() and x.dtype==np.float32
                       for x,shape in zip(tensors,SHAPES))
            path = dest/(r["digest"]+".pt")
            if not path.exists():
                torch.save({n:torch.from_numpy(v) for n,v in zip(KEYS,tensors)},path)
            assert d.identity(d.means(path))==r["digest"]
    for r in fits:
        entry = {j["method"]:j for j in rows if j["arm"]==r["arm"] and j["seed"]==r["seed"]}
        assert r["initial"]==entry["graduation"]["digest"]
        assert all(any(j["method"]==r["method"] and j["seed"]==r["seed"] and j["arm"]==r["arm"]
                       and int(j["age"])==age and int(j["available"]) for j in rows) for age in meta["marks"])
    return rows,meta


def requested(item,middle):
    if item["method"] in d.a.TASKS:
        return (item["method"],)
    if int(item["age"])==middle:
        return ("race",)
    return d.TASKS


def examine(job):
    path,task,key,initial = job
    row,bars,e = trial(path,task,key)
    q = e.trace[:row["stop"]+1]
    assert np.isfinite(q).all()
    swept,mm,native = "","",""
    if bars:
        assert task=="race" and len(bars)==3
        if initial:
            bs = rebuild(e,q)
            assert all((b["jump"],b["hit"]>=0)==(c["jump"],c["hit"]>=0)
                       for b,c in zip(bars,bs,strict=True))
            native = "match"
        if row["success"]:
            swept,mm = safety(e,q,bars)
    return dict(**row,trace=sha256(q.tobytes()).hexdigest(),native=native,sweep=swept,mm=mm)


def aggregate(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["actor"],r["skill"]].append(r)
    out = []
    for (actor,skill),g in groups.items():
        assert len({int(r["key"]) for r in g})==len(g)
        best = [int(r["finish"])/500 for r in g if int(r["success"]) and skill=="race"]
        info = {k:g[0][k] for k in ("arm","seed","method","best","age","available")}
        out.append(dict(actor=actor,**info,skill=skill,n=len(g),passes=sum(int(r["success"]) for r in g),
                        first=sum(int(r["prefix"])>0 for r in g),prefix=sum(int(r["prefix"]) for r in g),
                        hit=sum(int(r["hit"])>=0 for r in g),falls=sum(int(r["fall"])>=0 for r in g),
                        mean_m=round(sum(float(r["metres"]) for r in g)/len(g),6),
                        mean_s=round(sum(best)/len(best),6) if best else ""))
    return out


def run(source,dest,workers,tiny=False):
    start = monotonic()
    dest.mkdir(parents=True,exist_ok=False)
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        rows,info = restore(source,folder)
        if not tiny:
            assert info["marks"]==list(d.MARKS)
        index = defaultdict(list)
        for row in rows:
            for task in requested(row,info["marks"][0]):
                keys = RACE if task=="race" else RECALL
                if tiny:
                    keys = [431500]
                for k in keys:
                    index[(folder/(row["digest"]+".pt"),task,k,k==keys[0])].append(row)
        print(len(index),"distinct races and probes",flush=True)
        results = []
        with get_context("fork").Pool(workers) as pool:
            tested = pool.imap(examine,index,chunksize=5)
            for j,(persons,r) in enumerate(zip(index.values(),tested,strict=True),1):
                if j%200==0 or j==len(index):
                    print(j,"of",len(index),round(monotonic()-start,1),flush=True)
                for person in persons:
                    tag = {k:v for k,v in person.items() if k not in ("key","digest")}
                    results.append(dict(actor=person["key"],**tag,**r))
    save(dest/"starts.csv",results)
    report = aggregate(results)
    save(dest/"summary.csv",report)
    receipt = dict(races=list(RACE) if not tiny else [431500],lessons=list(RECALL) if not tiny else [431500],
                   seconds=monotonic()-start,rows=len(results),distinct=len(index),tiny=tiny,
                   source=sha(source/"receipt.json"),examiner=sha(Path(__file__)),
                   tests=sha(dest/"starts.csv"),scores=sha(dest/"summary.csv"))
    (dest/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    for item in report:
        if item["skill"]=="race" and int(item["age"])!=info["marks"][0]:
            print(item["actor"],item["passes"],item["prefix"])


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--tiny",action="store_true")
    a = p.parse_args()
    run(a.source,a.dest,a.workers,a.tiny)
