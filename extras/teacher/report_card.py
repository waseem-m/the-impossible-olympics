"""Pack and recheck Stage C without the training directory. Replay actual poses on request."""
from argparse import ArgumentParser
import csv
import gzip
from hashlib import sha256
from io import StringIO
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from academy.analysis import save
from academy.export import KEYS
from academy.train import sha
from teacher import distil as d,questions as q,recall as g

OUTPUT = d.MODULE/"evidence/recall"


def read(p):
    return json.loads(p.read_text())


def matches(rows,path):
    with TemporaryDirectory() as tmp:
        file = Path(tmp)/"check.csv"
        save(file,rows)
        assert file.read_bytes()==path.read_bytes(),path.name


def store(src,dest):
    results = src/"recall"
    dest.mkdir(parents=True,exist_ok=False)
    receipt = read(results/"receipt.json")
    assert not receipt["quick"]
    for path,h in receipt["files"].items():
        data = (results/path).read_bytes()
        assert sha256(data).hexdigest()==h
        if path=="starts.csv":
            (dest/(path+".gz")).write_bytes(gzip.compress(data,mtime=0))
        else:
            (dest/path).write_bytes(data)
    (dest/"receipt.json").write_bytes((results/"receipt.json").read_bytes())
    actors = {}
    proofs,logs = [],[]
    with TemporaryDirectory() as tmp:
        here = Path(tmp)
        for (seed,arm),origins in q.extract(here).items():
            pupils,records,history = g.inspect(src/"questions",here,seed,arm,origins,False)
            proofs.extend(records)
            logs.extend(history)
            for m,(running,still) in pupils.items():
                tensors = d.means(running)
                if running!=still:
                    assert m.endswith("-conditional")
                    tensors.extend(d.means(still)[4:])
                for i,v in enumerate(tensors):
                    actors[f"{arm}/{seed}/{m}/{i}"] = v.numpy()
    assert proofs==read(dest/"lineages.json")
    matches(logs,dest/"training.csv")
    with (dest/"actors.npz").open("xb") as f:
        np.savez_compressed(f,**actors)
    packet = dict(archive=sha(dest/"actors.npz"),receipt=sha(dest/"receipt.json"),
                  inputs=sha(q.DATA/"receipt.json"),count=len(actors),fits=len(proofs))
    (dest/"pack.json").write_text(json.dumps(packet,indent=2)+"\n")


def fetch(dest,here):
    packet = read(dest/"pack.json")
    assert packet["archive"]==sha(dest/"actors.npz") and packet["inputs"]==sha(q.DATA/"receipt.json")
    assert packet["receipt"]==sha(dest/"receipt.json")
    receipt = read(dest/"receipt.json")
    assert receipt["source"]==sha(Path(g.__file__)) and not receipt["quick"]
    data = gzip.decompress((dest/"starts.csv.gz").read_bytes())
    for name,h in receipt["files"].items():
        if name=="starts.csv":
            assert sha256(data).hexdigest()==h
        else:
            assert sha(dest/name)==h
    origins = q.extract(here)
    lineages = read(dest/"lineages.json")
    assert packet["fits"]==len(lineages)==len(origins)*len(g.CONDITIONS)==24
    index = {}
    with np.load(dest/"actors.npz",allow_pickle=False) as z:
        count = 0
        for record in lineages:
            arm,seed = record["arm"],record["seed"]
            guides = origins[seed,arm]
            method = f"{record['collection']}-{record['fit']}"
            assert record["guide"]=={k:d.identity(d.means(p)) for k,p in guides.items()}
            assert record["initial"]==record["guide"]["rollback"]
            assert record["rules"]==sha(d.MODULE/"QUERIES.md") and record["code"]==sha(Path(q.__file__))
            route = record["fit"]=="conditional"
            arrays = [z[f"{arm}/{seed}/{method}/{j}"] for j in range(8 if route else 6)]
            count += len(arrays)
            assert sum(t.size for t in arrays)==record["stored"]==8710+390*route
            assert all(np.isfinite(t).all() and t.dtype==np.float32 for t in arrays)
            files = []
            for key,params in (("moving",arrays[:6]),("still",arrays[:4]+arrays[-2:])):
                w = [torch.from_numpy(t) for t in params]
                digest = d.identity(w)
                assert digest==record[key]
                p = here/(digest+".pt")
                if not p.exists():
                    torch.save(dict(zip(KEYS,w,strict=True)),p)
                assert d.identity(d.means(p))==digest
                files.append(p)
            if route:
                assert record["moving"]==record["initial"]
            index[seed,arm,method] = files
        assert count==packet["count"]==len(z.files)
    paths = {}
    for (seed,arm),sources in origins.items():
        pupils = {m:index[seed,arm,m] for m in g.CONDITIONS}
        for name,skill,roads in g.cases(pupils,sources):
            paths[arm,seed,name,skill] = roads[int(skill in ("stand","recover"))]
    return paths,list(csv.DictReader(StringIO(data.decode())))


def verify(dest,workers=0):
    with TemporaryDirectory() as tmp:
        paths,exams = fetch(dest,Path(tmp))
        proof = read(dest/"receipt.json")
        roster = {(a,s,m,t,k) for a,s,m,t in paths for k in (g.RACE if t=="race" else g.RECALL)}
        assert len(roster)==len(exams)==proof["trials"]==6272
        jobs = {}
        for row in exams:
            label = row["arm"],int(row["seed"]),row["method"],row["skill"]
            k = int(row["key"])
            roster.remove((*label,k))
            t = label[-1]
            initial = k==(g.RACE if t=="race" else g.RECALL).start
            assert int(row["head"])==int(t in ("stand","recover"))
            assert bool(row["native"])==(t=="race" and initial)
            assert bool(row["sweep"])==(t=="race" and bool(int(row["success"])))
            key = paths[label],t,k,initial
            if key in jobs:
                assert jobs[key]["trace"]==row["trace"]
            jobs[key] = row
        assert not roster and len(jobs)==proof["distinct"]==4400
        table = g.summarize(exams)
        matches(table,dest/"scores.csv")
        for m in (*g.CONTROL,"lesson-end",*g.CONDITIONS):
            print(m,[sum(r["passes"] for r in table if r["skill"]==t and r["method"]==m)
                     if m!="lesson-end" or t!="race" else "-" for t in d.TASKS],flush=True)
        if workers:
            with get_context("fork").Pool(workers) as pool:
                for i,(ref,out) in enumerate(zip(jobs.values(),pool.imap(g.verify,jobs,chunksize=6),strict=True),1):
                    for k in ("trace","success","status","stop","prefix","hit","fall","native","sweep"):
                        assert ref[k]==str(out[k]),(k,ref[k],out[k])
                    if i%400==0:
                        print(i,len(jobs),"reconstructed",flush=True)


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--pack",type=Path)
    p.add_argument("--out",type=Path,default=OUTPUT)
    p.add_argument("--replay",type=int,metavar="WORKERS",default=0)
    a = p.parse_args()
    if a.pack:
        store(a.pack,a.out)
    verify(a.out,a.replay)
