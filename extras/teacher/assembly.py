"""Assemble the three within-career teachers per apprentice. Keep external ancestry explicit."""
from argparse import ArgumentParser
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import torch

from academy.analysis import save
from academy.export import KEYS,SHAPES,fingerprint,params
from academy.train import sha
from teacher import archive as a,distil as d,questions as q,relay as r
from clinic import compare as c,replicate as h

GROUP = tuple(range(3305,3317))
GRADES = range(436002,436050)
PRACTICE = ("paths-conditional","questions-conditional","questions-readout","questions-shared")
TEACHERS = ("stand","recover","rollback")
ARMS = ("rollback","route-recover",*PRACTICE)
RULES = d.MODULE/"DUAL.md"
HERE = d.MODULE/"evidence/dual"
BASE = "query-original"
LABEL = "apprentice"
assert sha(Path(c.__file__))=="9914a3d3d650d9153b23ea1dfea094c3673a340a57170930a3e5be0fe90d16cd"
assert sha(Path(h.__file__))=="0eacb561157cf1050a1d3929aea68ff078eedd1199d7bf901b934896f05d7ec7"


def standards():
    return dict(protocol=sha(RULES),code=sha(Path(__file__)),parent_weights=sha(Path(a.__file__)),
                methods=sha(d.MODULE/"QUERIES.md"),regression=sha(Path(q.__file__)),
                checker=sha(Path(c.__file__)),compact=sha(Path(h.__file__)),clinical=h.ad.files())


def sources(source,academy,dest,seeds):
    """Pack only mean layers. The 413 additional input columns must be identically zero."""
    dest.mkdir(parents=True,exist_ok=False)
    proofs,actors = [],{}
    for seed in seeds:
        raw = source/f"academy-{seed}-{BASE}"
        parent = a.source(academy,"academy",seed,128)
        reference = dict(arm="academy",seed=seed,unit=128,decisions=12582912,
                         source_sha256=sha(parent),mean_sha256=fingerprint(params(parent,"a").values()))
        record,_ = c.check_fit(raw,"adviser",BASE,parent,reference,h.ad.MARKS,GRADES)
        assert record["mode"]=="original" and record["steps"]==record["queries"]==262144
        for kind,unit in zip(TEACHERS,(4,12,128),strict=True):
            if kind=="rollback":
                path = raw/"32.pt"
                tensors = [w.numpy() for w in h.compact(path).values()]
            else:
                path = a.source(academy,"academy",seed,unit)
                tensors = list(params(path,"a").values())
            assert [v.shape for v in tensors]==list(SHAPES)
            digest = fingerprint(tensors)
            actors.update({f"{seed}/{kind}/{i}":x for i,x in enumerate(tensors)})
            proofs.append(dict(seed=seed,task=kind,unit=unit,steps=98304*unit,
                               assisted=record["queries"] if kind=="rollback" else 0,
                               expert=record["teacher"] if kind=="rollback" else "",
                               weights=digest,source=sha(path),graduate=reference["source_sha256"]))
    with (dest/"guides.npz").open("xb") as file:
        np.savez_compressed(file,**actors)
    note = dict(seeds=list(seeds),files=standards(),guides=proofs,actors=sha(dest/"guides.npz"))
    (dest/"origin.json").write_text(json.dumps(note,indent=2)+"\n")


def put(folder,tensors):
    assert len(tensors)==6 and all(v.shape==s and v.dtype==np.float32 and np.isfinite(v).all()
                                  for v,s in zip(tensors,SHAPES,strict=True))
    digest = fingerprint(tensors)
    path = folder/(digest+".pt")
    if not path.exists():
        torch.save({k:torch.from_numpy(v) for k,v in zip(KEYS,tensors,strict=True)},path)
    assert d.identity(d.means(path))==digest
    return path


def guides(dest,folder,seeds):
    info = r.read(dest/"origin.json")
    assert info["actors"]==sha(dest/"guides.npz") and info["files"]==standards()
    assert info["seeds"]==list(seeds)
    assert len(info["guides"])==len(seeds)*len(TEACHERS)
    result = {k:{} for k in seeds}
    with np.load(dest/"guides.npz",allow_pickle=False) as z:
        assert len(z.files)==len(seeds)*18
        for row in info["guides"]:
            seed,task = row["seed"],row["task"]
            assert task in TEACHERS and task not in result[seed]
            assert row["unit"]==dict(stand=4,recover=12,rollback=128)[task]
            assert row["steps"]==98304*row["unit"]
            assert row["assisted"]==262144*(task=="rollback")
            if task=="rollback":
                assert row["expert"]==h.sight.visitor()["sha256"]
            t = [z[f"{seed}/{task}/{i}"] for i in range(6)]
            p = put(folder,t)
            assert p.stem==row["weights"]
            result[seed][task] = p
    return result


def crosscheck(dest,clinic):
    """After the clinical branch is packaged, verify every moving teacher against its public copy."""
    records = h.read(clinic/"roster.csv")
    doc = r.read(clinic/"published.json")
    assert doc["kind"]=="paired" and doc["files"]["students.npz"]==sha(clinic/"students.npz")
    with TemporaryDirectory() as tmp,np.load(clinic/"students.npz",allow_pickle=False) as z:
        refs = guides(dest,Path(tmp),GROUP)
        for seed,cs in refs.items():
            row, = [v for v in records if int(v["parent"])==seed and v["arm"]==BASE]
            w = h.restore(z,row)
            assert cs["rollback"].stem==d.identity(w.values())
    print("Verified all",len(GROUP),"independently released racing policies")


def train(folder,target,seeds,workers,rounds):
    with TemporaryDirectory() as temp:
        origins = guides(folder,Path(temp),seeds)
        target.mkdir(parents=True,exist_ok=False)
        jobs = [(target,k,LABEL,origins[k],*method.split("-"),rounds) for k in seeds for method in PRACTICE]
        start = monotonic()
        with get_context("fork").Pool(workers) as pool:
            for j,info in enumerate(pool.imap_unordered(q.fit,jobs),1):
                print(j,len(jobs),*info,round(monotonic()-start,1),flush=True)


def package(folder,target,seeds,rounds):
    pupils,studies,log = {},[],[]
    for seed in seeds:
        for method in PRACTICE:
            p = target/f"{LABEL}-{seed}-{method}"
            record = r.read(p/"receipt.json")
            assert record["rounds"]==rounds and record["file"]==sha(p/"mean.npz")
            assert record["log"]==sha(p/"progress.csv")
            studies.append(record)
            log.extend(dict(seed=seed,method=method,**row) for row in r.rows(p/"progress.csv"))
            with np.load(p/"mean.npz",allow_pickle=False) as data:
                n = 8 if method.endswith("conditional") else 6
                assert len(data.files)==n
                pupils.update({f"{seed}/{method}/{i}":data[f"p{i}"] for i in range(n)})
    with (folder/"students.npz").open("xb") as f:
        np.savez_compressed(f,**pupils)
    save(folder/"training.csv",log)
    doc = dict(origin=sha(folder/"origin.json"),models=sha(folder/"students.npz"),
               history=sha(folder/"training.csv"),fits=studies,rows=sum(v["rows"] for v in studies),
               cpu=sum(v["cpu"] for v in studies),rounds=rounds)
    (folder/"training.json").write_text(json.dumps(doc,indent=2)+"\n")


def students(dest,folder,seeds=GROUP,rounds=q.ROUNDS):
    refs = guides(dest,folder,seeds)
    note = r.read(dest/"training.json")
    assert note["origin"]==sha(dest/"origin.json") and note["models"]==sha(dest/"students.npz")
    assert note["history"]==sha(dest/"training.csv") and note["rounds"]==rounds
    log = r.rows(dest/"training.csv")
    rows = len(seeds)*len(PRACTICE)*rounds
    assert len(log)==rows and note["rows"]==rows*q.COUNT
    index,methods = {},[(s,m) for s in seeds for m in PRACTICE]
    for key,bank in refs.items():
        base = bank["rollback"]
        index[key,"rollback"] = (base,base)
        index[key,"route-recover"] = (base,bank["recover"])
        for task in ("stand","recover"):
            index[key,"lesson-"+task] = (bank[task],bank[task])
    with np.load(dest/"students.npz",allow_pickle=False) as z:
        total,first = 0,{}
        for (seed,method),meta in zip(methods,note["fits"],strict=True):
            kind,arch = method.split("-")
            assert (meta["arm"],meta["seed"],meta["collection"],meta["fit"])==(LABEL,seed,kind,arch)
            assert meta["guide"]=={n:file.stem for n,file in refs[seed].items()}
            assert meta["initial"]==meta["guide"]["rollback"]
            assert meta["code"]==sha(Path(q.__file__)) and meta["rules"]==sha(d.MODULE/"QUERIES.md")
            assert meta["updates"]==q.BATCHES*rounds and meta["presentations"]==meta["updates"]*256
            assert meta["rows"]==q.COUNT*rounds and meta["rounds"]==rounds
            assert meta["rate"]==(.0002 if arch=="shared" else .001)
            assert meta["trainable"]==(8710 if arch=="shared" else 390)
            n = 8 if arch=="conditional" else 6
            total += n
            tensors = [z[f"{seed}/{method}/{i}"] for i in range(n)]
            assert sum(v.size for v in tensors)==meta["stored"]==8710+390*(n==8)
            running = put(folder,tensors[:6])
            still = put(folder,tensors[:4]+tensors[-2:])
            assert (running.stem,still.stem)==(meta["moving"],meta["still"])
            if n==8:
                assert running==refs[seed]["rollback"]
            index[seed,method] = (running,still)
            logs = [v for v in log if int(v["seed"])==seed and v["method"]==method]
            for i,v in zip(range(1,rounds+1),logs,strict=True):
                assert int(v["queries"])==q.COUNT and int(v["round"])==i
                assert v["batches"]==q.checksum([q.sample(seed,i).numpy()])
                teach = i==1 or kind=="paths"
                assert int(v["teacher_moves"])==q.COUNT*teach
                if teach:
                    assert v["labels"]==v["actions"] and int(v["changed"])==0
                if i==1:
                    signature = v["inputs"],v["labels"],v["actions"]
                    assert first.setdefault(seed,signature)==signature
        assert total==len(z.files)
    return index


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("action",choices=("origins","train","pack","check"))
    parser.add_argument("--dest",type=Path,default=HERE)
    parser.add_argument("--raw",type=Path)
    parser.add_argument("--source",type=Path)
    parser.add_argument("--academy",type=Path)
    parser.add_argument("--paired",type=Path)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--quick",action="store_true")
    args = parser.parse_args()
    seeds = (3301,) if args.quick else GROUP
    rounds = 2 if args.quick else q.ROUNDS
    if args.action=="origins":
        sources(args.source,args.academy,args.dest,seeds)
    elif args.action=="train":
        train(args.dest,args.raw,seeds,args.workers,rounds)
    else:
        if args.action=="pack":
            package(args.dest,args.raw,seeds,rounds)
        with TemporaryDirectory() as temp:
            print(len(students(args.dest,Path(temp),seeds,rounds)),"student configurations")
        if args.paired:
            assert not args.quick
            crosscheck(args.dest,args.paired)
