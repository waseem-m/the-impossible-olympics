"""Play every deployed decision rule from reset. No time table enters play()."""
from argparse import ArgumentParser
from functools import lru_cache
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic,process_time

import numpy as np
import torch

from choices import core as c, lock, outcomes as out, refine as r, repeated
from rival import game, live_test, track


@lru_cache(None)
def entries(source,tiny):
    return out.actors(source,tiny)


def rule(source,tiny,method,seed):
    record,params = entries(source,tiny)
    index = record["seeds"].index(seed)
    actor = {k:w[index].clone() for k,w in zip(r.WEIGHTS,params[method],strict=True)}
    return game.StopRule(actor)


def menu(seeds,tiny):
    for name,keys in (repeated.DEV if tiny else repeated.KEYS).items():
        for key in keys[:8]:
            for method in lock.METHODS:
                for s in seeds:
                    yield name,key,method,s


def run(job):
    folder,tiny,name,key,method,seed = job
    started = process_time()
    model = rule(folder,tiny,method,seed)
    j,digest,x,r = live_test.play(name,key,lock.inputs(method),model)
    return (dict(name=name,key=key,method=method,seed=seed,index=j,warning=track.TIMES[j]/125,
                 metres=x,recovery=r,trace=digest),process_time()-started)


def collect(folder,dest,tiny,workers):
    start = monotonic()
    torch.set_num_threads(1)
    info,_ = entries(folder,tiny)
    jobs = [(folder,tiny,*p) for p in menu(info["seeds"],tiny)]
    rows,cpu = [],0.
    dest.mkdir(parents=True,exist_ok=False)
    with get_context("fork").Pool(workers) as pool:
        for row,elapsed in pool.imap(run,jobs,chunksize=4):
            rows.append(row)
            cpu += elapsed
            if len(rows)%96==0 or len(rows)==len(jobs):
                print(len(rows),len(jobs),round(monotonic()-start,2),flush=True)
    r.write(dest/"played.csv",rows)
    receipt = dict(source=c.sha(Path(__file__)),actors=c.sha(folder/"selection.json"),
                   engine=repeated.access.REQUIRED,elapsed=monotonic()-start,workers=workers,
                   rows=len(rows),cpu=cpu,tiny=tiny,table=c.sha(dest/"played.csv"))
    (dest/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")


def check(folder,dest,tiny,field,scores):
    proof = out.load(dest/"receipt.json")
    assert proof["table"]==c.sha(dest/"played.csv") and proof["tiny"]==tiny
    assert proof["source"]==c.sha(Path(__file__)) and proof["engine"]==repeated.access.REQUIRED
    assert proof["actors"]==c.sha(folder/"selection.json")
    seeds = entries(folder,tiny)[0]["seeds"]
    tables = {name:out.field(field,name,tiny) for name in repeated.KEYS}
    rows = r.read_rows(dest/"played.csv")
    assert len(rows)==proof["rows"]
    with np.load(scores/"assignments.npz",allow_pickle=False) as z:
        indices = {k:z[k] for k in z.files}
    for row,(name,key,method,s) in zip(rows,menu(seeds,tiny),strict=True):
        assert (row["name"],int(row["key"]),row["method"],int(row["seed"]))==(name,key,method,s)
        t = tables[name]
        k, = np.flatnonzero(t.table.keys==key)
        j = int(row["index"])
        assert j==indices[name+"/"+method][seeds.index(s),k]
        assert float(row["warning"])==track.TIMES[j]/125
        assert t.proof[k,j]==row["trace"]
        assert t.outcomes[k,j,0]==float(row["metres"])
        assert t.outcomes[k,j,4]==float(row["recovery"])
    print(len(rows),"agreements in start, policy, onset, trajectory, distance and recovery")


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("locked",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--tiny",action="store_true")
    p.add_argument("--compare",type=Path,nargs=2,metavar=("FIELD","SCORES"))
    a = p.parse_args()
    if a.compare:
        check(a.locked,a.dest,a.tiny,*a.compare)
    else:
        collect(a.locked,a.dest,a.tiny,a.workers)
