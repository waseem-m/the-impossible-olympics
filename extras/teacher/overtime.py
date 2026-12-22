"""Predeclared output gain screen and disjoint handoff data. One frozen Spring lineage."""
from argparse import ArgumentParser
from functools import lru_cache
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic,process_time

import numpy as np
import torch

from academy.analysis import save
from academy.train import sha
from teacher import finish as f,finish_scores as g,relay as r,sprint_score as s

RULES = r.HERE/"OVERTIME.md"
GAINS = (1.25,1.5,2.,3.)
CHEAP = ("early","half","early-688")
FIT = "closing-head"
SCALE = {f"gain-{v:g}":v for v in GAINS}
SCREEN = (*CHEAP,"transplant",FIT,*SCALE)
SETS = tuple(range(8))
KEYS = range(438000,438048)


def practice(j):
    assert j in SETS
    k = 110000000+100*j
    return range(k,k+24)


def code():
    return dict(program=sha(Path(__file__)),exam=sha(Path(g.__file__)),fit=sha(Path(f.__file__)),
                body=sha(Path(r.__file__)),design=sha(RULES),archive=sha(r.LIBRARY/"ages.json"),
                pilot=sha(s.PUBLIC/"finish/receipt.json"),origin=sha(s.PUBLIC/"relay/training.csv"))


def gain(state,factor):
    assert len(state)==8 and factor>0
    for w,old in zip(state[:6],f.initial(),strict=True):
        assert torch.equal(w,old)
    params = list(state[:6])
    for old,new in zip(state[4:6],state[6:],strict=True):
        params.append(old+factor*(new-old))
    return params


def transplant():
    return f.initial()+[r.weights("late")[key] for key in r.KEYS[-2:]]


def paired(students,methods,task,key,archive=None):
    """Every alternative starts at reset. Compare all commands and poses before the switch."""
    rows = []
    assert methods[0]=="early"
    for m in methods:
        row,(q,x,u) = g.perform(students,m,task,key)
        if m=="early":
            q0,x0,u0 = q,x,u
        np.testing.assert_array_equal(q[0],q0[0])
        check = m=="early-688" or m in students
        count = min(f.TICK,len(u0)) if check else 0
        if check:
            np.testing.assert_array_equal(q[:4*count+1],q0[:4*count+1])
            np.testing.assert_array_equal(u[:count],u0[:count])
            np.testing.assert_array_equal(x[:count],x0[:count])
        rows.append(dict(**row,matching=count))
        if archive is not None and m=="early-688":
            path = archive/f"{task}-{key}.npz"
            with path.open("xb") as out:
                np.savez(out,x=x,u=u,q=q)
    return rows


@lru_cache(None)
def pilot():
    state = f.recover(s.PUBLIC/"finish")[FIT]
    actors = {"transplant":transplant(),FIT:state}
    actors.update({label:gain(state,v) for label,v in SCALE.items()})
    return actors


def one(job):
    root,task,key = job
    begin = process_time()
    if root is None:
        rows = paired(pilot(),SCREEN,task,key)
    else:
        rows = paired({},("early","early-688"),task,key,root)
        rows[-1]["file"] = sha(root/f"{task}-{key}.npz")
        rows[0]["file"] = ""
    return rows,process_time()-begin


def selection(pairs):
    def results(label):
        return [v for v in pairs if v["method"]==label and v["reference"]=="early-688"]
    baseline = sum(v["legal"] for v in results(FIT))
    entries = []
    for label in SCALE:
        rows = results(label)
        assert len(rows)==2
        wins = sum(v["wins"] for v in rows)
        losses = sum(v["losses"] for v in rows)
        total = sum(v["legal"] for v in rows)
        ok = wins>losses and total>=baseline and all(v["legal"]>=v["reference_legal"]-1 for v in rows)
        entries.append(dict(method=label,wins=wins,losses=losses,net=wins-losses,legal=total,eligible=int(ok)))
    best = max((v for v in entries if v["eligible"]),key=lambda v:(v["net"],v["legal"]),default=None)
    return [dict(**v,choose=int(v is best)) for v in entries]


def tables(rows):
    table = g.tables(rows,SCREEN)
    table["choice"] = selection(table["comparisons"])
    return table


def check(root,mode,quick=False,raw=False):
    doc = r.read(root/"receipt.json")
    assert doc["sources"]==code() and doc["mode"]==mode and doc["quick"]==quick
    assert all(sha(root/k)==v for k,v in doc["checks"].items())
    train = mode=="collect"
    rows = r.rows(root/"attempts.csv")
    cases = [(t,k,m) for _,t,k in jobs(root,mode,quick)
             for m in (("early","early-688") if train else SCREEN)]
    assert doc["n"]==len(rows)==len(cases) and doc["commands"]==sum(int(v["steps"]) for v in rows)
    old = {(v["skill"],int(v["key"]),v["method"]):v for v in s.check_training(s.PUBLIC/"relay")}
    for row,(t,k,m) in zip(rows,cases,strict=True):
        assert (row["skill"],int(row["key"]),row["method"])==(t,k,m)
        assert int(row["success"])==(row["status"]=="pass")==bool(row["sweep"])
        if m not in ("early","half"):
            assert int(row["matching"])==min(f.TICK,int(row["steps"]))
        if not train and m in CHEAP:
            record = old[t,k,m]
            assert all(record[z]==row[z] for z in ("trace","actions","stop","hit","success"))
        if train and m=="early-688" and raw:
            p = root/f"raw/{t}-{k}.npz"
            assert sha(p)==row["file"]
            with np.load(p,allow_pickle=False) as z:
                x,q,u = z["x"],z["q"],z["u"]
            assert r.digest(q)==row["trace"] and r.digest(u)==row["actions"]
            assert len(x)==int(row["steps"]) and x.shape[1]==413 and len(x)==len(u)
            for n in (0,min(687,len(x)-1),min(688,len(x)-1),len(x)-1):
                np.testing.assert_array_equal(u[n],r.decision("early-688",x[n]))
    if not train:
        stats = tables(rows)
        for name,block in stats.items():
            s.same(root/f"{name}.csv",block)
        print("Gain selection",stats["choice"])
    print("Verified",len(rows),"races",mode)
    return rows


def jobs(root,mode,quick):
    if mode=="collect":
        return [(root/"raw",t,k) for j in (SETS[:1] if quick else SETS)
                for t in r.TASKS for k in (practice(j)[:1] if quick else practice(j))]
    return [(None,t,k) for t in r.TASKS for k in (r.TRAIN[:1] if quick else r.TRAIN)]


def run(root,mode,workers,quick):
    root.mkdir(parents=True,exist_ok=False)
    if mode=="collect":
        (root/"raw").mkdir()
    else:
        pilot()
    start = monotonic()
    tasks = jobs(root,mode,quick)
    data,cpu = [],0.
    with get_context("fork").Pool(workers) as pool:
        for i,(rows,seconds) in enumerate(pool.imap(one,tasks),1):
            data.extend(rows)
            cpu += seconds
            if i%8==0 or i==len(tasks):
                print(i,len(tasks),round(monotonic()-start,2),flush=True)
    save(root/"attempts.csv",data)
    if mode=="screen":
        for name,block in tables(data).items():
            save(root/f"{name}.csv",block)
    stamp = dict(sources=code(),n=len(data),mode=mode,quick=quick,cpu=cpu,seconds=monotonic()-start,
                 commands=sum(v["steps"] for v in data),checks={v.name:sha(v) for v in sorted(root.iterdir()) if v.is_file()})
    (root/"receipt.json").write_text(json.dumps(stamp,indent=2)+"\n")


if __name__=="__main__":
    a = ArgumentParser()
    a.add_argument("mode",choices=("screen","collect"))
    a.add_argument("folder",type=Path)
    a.add_argument("--run",action="store_true")
    a.add_argument("--quick",action="store_true")
    a.add_argument("--raw",action="store_true")
    a.add_argument("--workers",type=int,default=2)
    args = a.parse_args()
    if args.run:
        run(args.folder,args.mode,args.workers,args.quick)
    check(args.folder,args.mode,args.quick,args.raw)
