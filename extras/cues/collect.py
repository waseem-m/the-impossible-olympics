"""Finite, read-only exercises on verified development checkpoints. No learner is constructed."""
from argparse import ArgumentParser
import csv
import json
from multiprocessing import get_context
import os
from pathlib import Path
from time import process_time, monotonic

from cues import testbed as t


def versions():
    here = t.HERE
    paths = (Path(__file__),Path(t.__file__),here/"PROTOCOL.md",
             *(here.parent/"academy"/f"{k}.py" for k in ("exam","environment","export")),
             here.parent/"live/actors.py",here.parent/"geometry.py",here.parent/"measure.py",
             here.parent/"live/models/walker2d.xml")
    return {p.name:t.sha(p) for p in paths}


def design(part,seeds,methods):
    if part=="group":
        for seed in seeds:
            for method in methods:
                for key in t.KEYS24[:6]:
                    if (seed,method)!=(4101,"coach"):
                        yield seed,method,128,key,t.BASIC
        return
    for key in t.KEYS24:
        if part=="first":
            yield 4101,"coach",128,key,t.BASIC+("solid",)+t.ORIGINAL
        elif part=="signal":
            yield 4101,"coach",128,key,t.PARTS
        elif part=="old":
            for u in t.HOURS[:-1]:
                yield 4101,"coach",u,key,t.BASIC
    if part=="first":
        for key in t.BLOCK[24:]:
            yield 4101,"coach",128,key,("race",)


def one(job):
    path,seed,method,unit,key,modes = job
    start = process_time()
    tapes = {m:t.integrate(path,key,m) for m in modes}
    if "flat8" in modes:
        t.matched(tapes)
    rows = []
    for mode,tape in tapes.items():
        if mode in t.ORIGINAL and key in (411000,411005):
            t.audit_native(path,key,mode,tape)
        gap = t.margin(tape,key) if mode=="stride" else ("",)*3
        rows.append(dict(seed=seed,method=method,unit=unit,**tape.row,gap1=gap[0],gap2=gap[1],gap3=gap[2]))
    return rows,process_time()-start


def play(dest, part, seeds, methods, workers, root):
    tasks = list(design(part,seeds,methods))
    assert tasks and len(tasks)==len(set(tasks))
    files = {(s,a,u):t.raw(root,a,s,u) for s,a,u,_,_ in tasks}
    anchors = [{"seed":s,"method":a,"unit":u,"mean":t.identity(f),"source":t.sha(f)}
               for (s,a,u),f in files.items()]
    jobs = [(files[s,a,u],s,a,u,k,v) for s,a,u,k,v in tasks]
    start,seconds,n,moves = monotonic(),0.,0,0
    dest.mkdir(parents=True,exist_ok=False)
    target = dest/"counterfactuals.csv"
    with target.open("x") as f, get_context("fork").Pool(workers) as pool:
        for i,(rows,elapsed) in enumerate(pool.imap(one,jobs),1):
            if i==1:
                writer = csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
            n += len(rows)
            moves += sum(r["moves"] for r in rows)
            seconds += elapsed
            if i%6==0 or i==len(jobs):
                print(i,len(jobs),n,round(monotonic()-start,1),flush=True)
    proof = dict(sources=versions(),part=part,seeds=seeds,methods=methods,parents=anchors,
                 cpu=seconds,wall=monotonic()-start,workers=workers,rows=n,commands=moves,
                 digest=t.sha(target))
    with (dest/"receipt.json").open("x") as f:
        json.dump(proof,f,indent=2)
        f.write("\n")


def inspect(dest):
    proof = t.load(dest/"receipt.json")
    assert proof["sources"]==versions()
    target = dest/"counterfactuals.csv"
    assert t.sha(target)==proof["digest"]
    with target.open() as f:
        data = list(csv.DictReader(f))
    index = {(v["seed"],v["method"],v["unit"]):v["mean"] for v in proof["parents"]}
    tasks = design(proof["part"],proof["seeds"],proof["methods"])
    order = ((s,a,u,k,m) for s,a,u,k,modes in tasks for m in modes)
    for row,(s,a,u,k,m) in zip(data,order,strict=True):
        assert (int(row["seed"]),row["method"],int(row["unit"]),int(row["key"]),row["mode"])==(s,a,u,k,m)
        assert row["weights"]==index[s,a,u]
        assert int(row["reach16"])==int(int(row["at16"])>=0)
        assert int(row["reach24"])==int(int(row["at24"])>=0)
        for name in ("poses","inputs","actions"):
            assert len(bytes.fromhex(row[name]))==32
    assert len(data)==proof["rows"] and sum(int(r["moves"]) for r in data)==proof["commands"]
    return data


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("dest",type=Path)
    p.add_argument("--part",choices=("group","first","signal","old"))
    p.add_argument("--seeds",type=int,nargs="+",choices=t.SEEDS,default=[4101])
    p.add_argument("--methods",nargs="+",choices=t.METHODS,default=["coach"])
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--root",type=Path)
    opt = p.parse_args()
    if opt.part:
        root = opt.root or Path(os.environ["OLYMPICS_MEMORY_EXTRAS"])/"results/memory"
        play(opt.dest,opt.part,opt.seeds,opt.methods,opt.workers,root)
    print("Audited",len(inspect(opt.dest)),"trajectories")
