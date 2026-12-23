"""Distinguish supervised transfer from simply teaching a new policy the same lesson."""
from argparse import ArgumentParser
import gzip
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic,process_time

import numpy as np
import torch

from academy import exam,examine,umpire
from academy.analysis import save
from academy.export import KEYS,fingerprint
from academy.projection import digest
from academy.train import sha
from clinic import starting as st,replicate as a

NAMES = (st.ORIGINAL,*st.OTHERS)
AGES = st.TIMES


def sources(kind):
    return dict(method=sha(Path(__file__)),rules=sha(st.BASE/"HEAD_START.md"),
                learning=sha(Path(st.__file__)),teacher=st.ad.files(),from_archive=sha(a.BASE/kind/"published.json"),
                initial=sha(st.INITS/"random.npz"),reference=sha(Path(a.__file__)),
                scoring={Path(m.__file__).name:sha(Path(m.__file__)) for m in (exam,examine,umpire)})


def catalog(root,kind):
    parity = st.equality(root,root/"entry-check")
    weights,history,records = {},[],[]
    for s in st.GROUPS[kind]:
        match = None
        for arm in NAMES:
            path = st.location(root,kind,arm,s)
            meta,log = st.check(path,arm,s,kind)
            proof = meta["proof"]
            assert proof["decisions"]==(0 if arm=="fresh" else st.PRIOR)
            controls = (log[0]["labels"],[r["samples"] for r in log],[r["teacher_actions"] for r in log])
            if match is None:
                match = controls
            assert match==controls
            history.append(dict(source=arm,seed=s,prior=proof["decisions"],teacher=meta["teacher"],
                                labels=log[0]["labels"],samples=digest(np.frombuffer("".join(controls[1]).encode(),np.uint8)),
                                decisions=meta["steps"],queries=meta["queries"],updates=meta["optimizer"],
                                presentations=meta["optimizer"]*st.ad.MINI,
                                episodes=sum(int(v["starts"]) for v in log),
                                cpu=meta["cpu"],seconds=meta["seconds"],setup=meta["setup"],log=meta["log"]))
            for stage in AGES:
                tensors = a.compact(path/f"{stage}.pt")
                assert tensors[KEYS[0]].shape==(64,64)
                mark = fingerprint(w.numpy() for w in tensors.values())
                if stage==0:
                    assert mark==proof["mean_sha256"]
                records.append(dict(source=arm,seed=s,stage=stage,original=meta["snapshots"][str(stage)],mean=mark))
                if arm!=st.ORIGINAL and stage:
                    for i,w in enumerate(tensors.values()):
                        weights[f"{s}/{arm}/{stage}/{i}"] = w.numpy()
    return parity,history,records,weights


def references(kind):
    return {(int(v["parent"]),st.ORIGINAL,int(v["mark"]),int(v["key"])):v
            for v in a.check(a.BASE/kind,kind) if v["arm"] in (st.ARM,"frozen")}


def attempts(kind):
    return [(s,arm,k,key) for s in st.GROUPS[kind] for arm in NAMES for k in AGES for key in st.exam_keys(kind)]


def one(job):
    path,case = job
    cpu = process_time()
    s,arm,k,key = case
    r,b,e = exam.trial(path,"race",key)
    q = e.trace[:r["stop"]+1]
    truth = umpire.rebuild(e,q)
    assert all((left["jump"],left["hit"]>=0)==(right["jump"],right["hit"]>=0)
               for left,right in zip(b,truth,strict=True))
    sweep,_ = examine.safety(e,q,b) if r["success"] else ("","")
    v = dict(r,trace=digest(q),sweep=sweep)
    return case,v,process_time()-cpu


def slim(case,v):
    s,arm,age,key = case
    return dict(seed=s,source=arm,age=age,key=key,passed=int(v["success"]),stop=int(v["stop"]),status=v["status"],
                prefix=int(v["prefix"]),fall=int(v["fall"]),hit=int(v["hit"]),sweep=v["sweep"],poses=v["trace"])


def compare(x,y):
    mask = (x<=6000)&(y<=6000)
    delta = (x-y)[mask]*.002
    result = dict(wins=int((x<y).sum()),losses=int((x>y).sum()),tie=int((delta==0).sum()),
                  both_failed=int(((x>6000)&(y>6000)).sum()),joint=len(delta),
                  mean_s=np.mean(delta) if delta.size else None,median_s=np.median(delta) if delta.size else None)
    assert result["wins"]+result["losses"]+result["tie"]+result["both_failed"]==x.size
    return result


def interval(effects,draws=24000):
    u,k = effects[0].shape
    rng = np.random.default_rng(643821)
    a = rng.multinomial(u,np.full(u,1/u),draws)
    b = rng.multinomial(k,np.full(k,1/k),draws)
    return [np.quantile(((a@x)*b).sum(1)/(u*k),[.0125,.9875]) for x in effects]


def tables(rows,kind):
    keys = st.exam_keys(kind)
    seeds = st.GROUPS[kind]
    for v,(s,method,k,key) in zip(rows,attempts(kind),strict=True):
        assert (int(v["seed"]),v["source"],int(v["age"]),int(v["key"]))==(s,method,k,key)
        ok = int(v["passed"])
        assert ok==(v["status"]=="pass")==bool(v["sweep"])
        assert 0<int(v["stop"])<=6000 and 0<=int(v["prefix"])<=3
        assert len(bytes.fromhex(v["poses"]))==32
        if ok:
            assert int(v["fall"])==int(v["hit"])==-1 and int(v["prefix"])==3
    summaries,students,areas = [],[],[]
    finals = {}
    for source in NAMES:
        curve = []
        for k in AGES:
            block = [r for r in rows if r["source"]==source and int(r["age"])==k]
            times = np.array([int(v["stop"]) if int(v["passed"]) else 6001 for v in block]).reshape(len(seeds),len(keys))
            valid = times<6001
            prefix = [int(v["prefix"]) for v in block]
            curve.append(valid.mean(axis=1))
            summaries.append(dict(source=source,stage=k,steps=k*st.ad.ROWS,n=len(block),
                                  passes=int(valid.sum()),rate=valid.mean(),prefix=np.mean(prefix),
                                  hits=sum(int(v["hit"])>=0 for v in block),falls=sum(int(v["fall"])>=0 for v in block),
                                  overlap=sum(v["sweep"]=="overlap" for v in block),
                                  mean_s=np.mean(times[valid])*.002 if valid.any() else None))
            students.extend(dict(source=source,seed=s,stage=k,passes=sum(b),n=len(b))
                            for s,b in zip(seeds,valid,strict=True))
        finals[source] = times
        area = np.trapezoid(np.stack(curve),x=AGES,axis=0)/AGES[-1]
        areas.append(dict(source=source,area=area.mean(),min_area=area.min(),max_area=area.max()))
    base = finals[st.ORIGINAL]
    effects = [np.subtract(base<6001,finals[y]<6001,dtype=float) for y in st.OTHERS]
    contrasts = []
    for label,effect,bound in zip(st.OTHERS,effects,interval(effects),strict=True):
        values = effect.mean(axis=1)
        contrasts.append(dict(source=st.ORIGINAL,reference=label,diff_pp=100*effect.mean(),
                              lower=100*bound[0],upper=100*bound[1],better=sum(values>0),same=sum(values==0),
                              worse=sum(values<0),**compare(base,finals[label])))
    return dict(summary=summaries,students=students,area=areas,comparisons=contrasts)


def run(root,kind,dest,workers):
    start = monotonic()
    prior = references(kind)
    parity,history,records,weights = catalog(root,kind)
    dest.mkdir(parents=True,exist_ok=False)
    save(dest/"ledger.csv",history)
    save(dest/"means.csv",records)
    with (dest/"learned.npz").open("xb") as f:
        np.savez_compressed(f,**weights)
    jobs = []
    cpu = 0.
    with TemporaryDirectory() as tmp:
        for s in st.GROUPS[kind]:
            for arm in st.OTHERS:
                for k in AGES:
                    p = Path(tmp)/f"{s}-{arm}-{k}.pt"
                    file = st.location(root,kind,arm,s)/f"{k}.pt"
                    torch.save(a.compact(file),p)
                    jobs.extend((p,(s,arm,k,key)) for key in st.exam_keys(kind))
        with get_context("fork").Pool(workers) as pool:
            for i,(case,v,seconds) in enumerate(pool.imap(one,jobs,chunksize=4),1):
                cpu += seconds
                assert case not in prior
                prior[case] = v
                if i%128==0 or i==len(jobs):
                    print(i,len(jobs),round(monotonic()-start,1),flush=True)
        rows = [slim(case,prior[case]) for case in attempts(kind)]
        f = Path(tmp)/"exam.csv"
        save(f,rows)
        (dest/"starts.csv.gz").write_bytes(gzip.compress(f.read_bytes(),mtime=0))
    for k,table in tables(rows,kind).items():
        save(dest/f"{k}.csv",table)
    doc = dict(kind=kind,sources=sources(kind),first=parity,cpu=cpu,elapsed=monotonic()-start,
               new=len(jobs),reused=len(rows)-len(jobs),files={p.name:sha(p) for p in sorted(dest.iterdir())})
    (dest/"receipt.json").write_text(json.dumps(doc,indent=2)+"\n")


def verify(kind,dest):
    record = a.doc(dest/"receipt.json")
    assert record["kind"]==kind and record["sources"]==sources(kind)
    assert all(sha(dest/f)==h for f,h in record["files"].items())
    prior = references(kind)
    seeds = st.GROUPS[kind]
    assert record["reused"]==len(prior) and record["new"]==2*len(prior)
    bills = a.read(dest/"ledger.csv")
    assert len(bills)==3*len(seeds)
    for seed in seeds:
        subset = [v for v in bills if int(v["seed"])==seed]
        assert tuple(v["source"] for v in subset)==NAMES
        for field in ("labels","teacher","samples"):
            assert len({v[field] for v in subset})==1
        for v in subset:
            assert int(v["prior"])==(0 if v["source"]=="fresh" else st.PRIOR)
            assert int(v["queries"])==int(v["decisions"])==st.CAP
            assert int(v["updates"])==7168 and int(v["presentations"])==7168*256
    expected = [(s,n,k) for s in seeds for n in NAMES for k in AGES]
    with np.load(dest/"learned.npz",allow_pickle=False) as z:
        assert len(z.files)==len(seeds)*2*(len(AGES)-1)*6
        for v,(seed,name,k) in zip(a.read(dest/"means.csv"),expected,strict=True):
            assert (int(v["seed"]),v["source"],int(v["stage"]))==(seed,name,k)
            if name==st.ORIGINAL:
                continue
            if k==0:
                with st.parent(name,seed) as (_,proof):
                    assert v["mean"]==proof["mean_sha256"]
            else:
                weights = [z[f"{seed}/{name}/{k}/{j}"] for j in range(6)]
                assert weights[0].shape==(64,64) and fingerprint(weights)==v["mean"]
    rows = a.read(dest/"starts.csv.gz")
    for row,case in zip(rows,attempts(kind),strict=True):
        if case in prior:
            assert {k:str(v) for k,v in slim(case,prior[case]).items()}==row
    with TemporaryDirectory() as tmp:
        for tab,data in tables(rows,kind).items():
            f = Path(tmp)/(tab+".csv")
            save(f,data)
            assert f.read_bytes()==(dest/f.name).read_bytes()
    print("Recomputed",kind,len(rows),"trials,",record["new"],"new,",record["reused"],"linked")
    print((dest/"comparisons.csv").read_text())


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("kind",choices=(st.PILOT,st.FULL))
    parser.add_argument("--pack",type=Path)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--dest",type=Path)
    cfg = parser.parse_args()
    directory = cfg.dest or st.INITS/cfg.kind
    if cfg.pack:
        run(cfg.pack,cfg.kind,directory,cfg.workers)
    verify(cfg.kind,directory)
