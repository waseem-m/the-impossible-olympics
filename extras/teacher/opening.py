"""One student's stable opening and finishing readouts. No grading data enter a fit."""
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
from teacher import (distil as d,duel,finish as f,last_stride as last,overtime as o,
                     relay as r,sprint_score as s)

DESIGN = r.HERE/"OPENING.md"
SCREEN = s.PUBLIC/"opening-pilot"
PUPILS = s.PUBLIC/"openings"
SOURCE = s.PUBLIC/"open-practice"
SHORT = (-1,)
TICKS = (250,500,688)
NEW = range(440004,440052)
SELECTION = s.PUBLIC/"opening-study"


def code():
    return dict(script=sha(Path(__file__)),plan=sha(DESIGN),teacher=sha(Path(r.__file__)),
                features=sha(r.LIBRARY/"ages.json"),ancestry=sha(s.PUBLIC/"relay/receipt.json"),
                objective=sha(Path(d.__file__)),signature=sha(Path(s.__file__)))


def training(pilot):
    return [(rep,task,k) for rep in (SHORT if pilot else o.SETS) for task in r.TASKS
            for k in (r.TRAIN if pilot else o.practice(rep))]


def add(file,raw,row):
    with np.load(file,allow_pickle=False) as z:
        q,x,u = z["q"],z["x"],z["u"]
    assert sha(file)==row["archive"]
    n = int(row["steps"])
    assert len(q)==int(row["stop"])+1 and x.shape==(n,413) and u.shape==(n,6)
    assert r.digest(q)==row["trace"] and r.digest(u)==row["actions"]
    assert np.isfinite(x).all()
    for j in {0,n//2,n-1,min(n-1,f.TICK-1)}:
        np.testing.assert_array_equal(u[j],r.decision("half",x[j]))
    n = min(f.TICK,n)
    assert (x[:n,17]>f.LIMIT).all()
    if len(x)>n:
        assert x[n,17]<=f.LIMIT
    raw.append(np.concatenate((x[:n],u[:n]),axis=1).astype(np.float32))


def hash_rows(rows):
    return r.digest(np.ascontiguousarray(rows))


def one(job):
    root,rep,task,k = job
    time = process_time()
    row,(q,x,u) = r.race(k,task,lambda obs:r.decision("half",obs),record=True)
    path = root/"raw"/f"{task}-{k}.npz"
    with path.open("xb") as out:
        np.savez(out,q=q,x=x,u=u)
    return dict(method="half",rep=rep,**row,archive=sha(path)),process_time()-time


def collect(root,workers):
    """Only for an advanced opening. Use the preassigned training sets and all their failures."""
    from teacher import opening_test
    assert opening_test.promoted() is not None
    start = monotonic()
    (root/"raw").mkdir(parents=True,exist_ok=False)
    jobs = [(root,*v) for v in training(False)]
    rows,expense = [],0.
    with get_context("fork").Pool(workers) as pool:
        for i,(row,bill) in enumerate(pool.imap(one,jobs),1):
            rows.append(row)
            expense += bill
            if i%24==0:
                print("collected",i,len(jobs),round(monotonic()-start,2),flush=True)
    save(root/"practice.csv",rows)
    stamp = dict(code=code(),rows=len(rows),commands=sum(v["steps"] for v in rows),cpu=expense,
                 elapsed=monotonic()-start,observations=sha(root/"practice.csv"),
                 choice=sha(SELECTION/"choice.csv"))
    (root/"receipt.json").write_text(json.dumps(stamp,indent=2)+"\n")


def source(folder,pilot):
    if pilot:
        assert sha(folder/"training.csv")==sha(s.PUBLIC/"relay/training.csv")
        rows = [dict(v,rep=-1) for v in s.check_training(folder) if v["method"]=="half"]
    else:
        receipt = r.read(folder/"receipt.json")
        assert receipt["code"]==code() and receipt["observations"]==sha(folder/"practice.csv")
        assert receipt["choice"]==sha(SELECTION/"choice.csv")
        rows = r.rows(folder/"practice.csv")
        assert receipt["rows"]==len(rows) and receipt["commands"]==sum(int(v["steps"]) for v in rows)
    for v,(rep,task,k) in zip(rows,training(pilot),strict=True):
        assert (int(v["rep"]),v["skill"],int(v["key"]))==(rep,task,k) and v["method"]=="half"
        duel.check(v)
    return rows


def sampling(lengths,seed):
    start = np.cumsum([0]+lengths[:-1])
    draws = np.random.default_rng(seed).random((2,f.UPDATES,f.SIZE))
    index = (len(lengths)*draws[0]).astype(int)
    return start[index]+(np.array(lengths)[index]*draws[1]).astype(int)


def schedules(rows,pilot):
    result,ops = [],[]
    offset = 0
    for rep in (SHORT if pilot else o.SETS):
        seed = 88400 if pilot else 88500+rep
        lens = [min(f.TICK,int(row["steps"])) for row in rows if int(row["rep"])==rep]
        assert len(lens)==48
        plan = sampling(lens,seed)
        assert 0<=plan.min() and plan.max()<sum(lens)
        result.append(dict(rep=rep,seed=seed,used=sum(lens),sample=hash_rows(plan)))
        ops.append(plan+offset)
        offset += sum(lens)
    return result,np.stack(ops,axis=1)


def optimize(data,index):
    """No gradient through the hidden representation. One independent optimizer state per fit."""
    n = index.shape[1]
    initial = [u.expand(n,*u.shape).clone().to(data.device) for u in f.initial()]
    heads = [h.clone().requires_grad_() for h in initial[-2:]]
    model = torch.optim.Adam(heads,lr=last.RATE,eps=1.e-5)
    logs = []
    for ix in index:
        flat = data.index_select(0,ix.flatten()).reshape(n,f.SIZE,419)
        raw = d.forward(initial[:-2]+heads,flat[:,:,:413])
        loss = d.discrepancy(raw,flat[:,:,413:])
        model.zero_grad(set_to_none=True)
        loss.sum().backward()
        grad = d.bound(heads)
        model.step()
        logs.append(torch.stack((loss.detach(),grad)))
    history = torch.stack(logs).cpu().numpy()
    assert np.isfinite(history).all() and history.shape==(len(index),2,n)
    assert all(int(v["step"])==len(index) for v in model.state.values())
    return [[w[i].detach().cpu() for w in heads] for i in range(n)],history


def fit(root,dest,pilot,device):
    time,cpu = monotonic(),process_time()
    backend = d.configure(device)
    rows = source(root,pilot)
    raw = []
    for v in rows:
        filename = f'{v["skill"]}-{v["key"]}'+("-half" if pilot else "")+".npz"
        add(root/"raw"/filename,raw,v)
    entries,tape = schedules(rows,pilot)
    data = np.concatenate(raw)
    assert len(data)==sum(v["used"] for v in entries)
    x = torch.from_numpy(data).to(device)
    indices = torch.as_tensor(tape,device=device)
    tick = monotonic()
    heads,log = optimize(x,indices)
    elapsed = monotonic()-tick
    arrays,curve = {},[]
    for j,(v,pair) in enumerate(zip(entries,heads,strict=True)):
        for a,w in enumerate(pair):
            arrays[f'{v["rep"]}/{a}'] = w.numpy()
        v["weights"] = d.identity(pair)
        for i in range(0,f.UPDATES,32):
            y = log[i:i+32,:,j]
            curve.append(dict(rep=v["rep"],step=i+32,loss=y[:,0].mean(),gradient=y[:,1].mean()))
    dest.mkdir(parents=True,exist_ok=False)
    with (dest/"readouts.npz").open("xb") as out:
        np.savez_compressed(out,**arrays)
    save(dest/"curve.csv",curve)
    receipt = dict(code=code(),pilot=pilot,practice=sha(root/"receipt.json"),
                   entries=entries,samples=hash_rows(data),initial=d.identity(f.initial()),
                   parameters=sum(w.numel() for w in heads[0]),steps=f.UPDATES,batch=f.SIZE,
                   actor=sha(dest/"readouts.npz"),history=sha(dest/"curve.csv"),
                   lr=last.RATE,device=device,hardware=backend,torch=torch.__version__,
                   cpu=process_time()-cpu,optimizer=elapsed,elapsed=monotonic()-time)
    (dest/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(len(entries),"readouts",len(data),"training commands",backend,elapsed)


@lru_cache(None)
def restore(folder,root,pilot):
    doc = r.read(folder/"receipt.json")
    assert doc["pilot"]==pilot and doc["code"]==code() and doc["practice"]==sha(root/"receipt.json")
    assert doc["actor"]==sha(folder/"readouts.npz") and doc["history"]==sha(folder/"curve.csv")
    assert (doc["lr"],doc["parameters"],doc["initial"])==(last.RATE,390,d.identity(f.initial()))
    assert (doc["steps"],doc["batch"])==(f.UPDATES,f.SIZE)
    entries,_ = schedules(source(root,pilot),pilot)
    output = {}
    with np.load(folder/"readouts.npz",allow_pickle=False) as z:
        assert len(z.files)==len(entries)*2
        for old,record in zip(entries,doc["entries"],strict=True):
            key = old["rep"]
            heads = [torch.from_numpy(z[f"{key}/{j}"]) for j in range(2)]
            assert all(torch.isfinite(w).all() for w in heads)
            assert tuple(w.shape for w in heads)==(torch.Size([6,64]),torch.Size([6]))
            assert dict(old,weights=d.identity(heads))==record
            output[key] = heads
    return output


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("mode",choices=("pilot","collect","learn","check","check-pilot"))
    p.add_argument("--source",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    a = p.parse_args()
    pilot = a.mode in ("pilot","check-pilot")
    root = a.source or (s.PUBLIC/"relay" if pilot else SOURCE)
    dest = a.out or (SCREEN if pilot else PUPILS)
    if a.mode=="collect":
        assert a.out
        collect(a.out,a.workers)
    else:
        if a.mode in ("pilot","learn"):
            assert a.source and a.out
            fit(root,dest,pilot,a.device)
        print("Verified opening readouts",list(restore(dest,root,pilot)))
