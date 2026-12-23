"""A past-only archive, a two-instant exchange and a fixed practice decision."""
from argparse import ArgumentParser
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, process_time
import json

import numpy as np
import torch

from academy.analysis import save
from academy.export import fingerprint
from academy.train import sha
from teacher import relay as r
from clinic import visitor_audit as native

BASE = r.CLINIC/"clinic/evidence/budget"
RULES = r.HERE/"LAST_BAR.md"
DEST = r.HERE/"evidence/last-bar"
AGES = ("960","896","768","0")
NETWORK = (*AGES,"parameters")
STATIC = (*NETWORK,"commands")
CUTS = (500,650)
SWAPS = {f"{i}-to-{method}":(i,method) for i in CUTS for method in STATIC[1:]}
PATHS = (*STATIC,*SWAPS)
TRAIN = range(120000000,120000012)
TEST = range(441000,441024)
torch.set_num_threads(1)


def sources():
    return dict(code=sha(Path(__file__)),rules=sha(RULES),race=sha(Path(r.__file__)),
                audit=sha(Path(native.__file__)),actors=sha(BASE/"receipt.json"))


@lru_cache(None)
def archive():
    doc = r.read(BASE/"receipt.json")
    assert sha(BASE/"means.npz")==doc["files"]["means.npz"]
    data = {}
    with np.load(BASE/"means.npz",allow_pickle=False) as z:
        for age in AGES:
            w = [z[f"{age}/{k}"] for k in range(6)]
            assert fingerprint(w)==doc["actors"][age]["mean"]
            assert all(np.isfinite(x).all() for x in w)
            data[age] = dict(zip(r.KEYS,map(torch.from_numpy,w),strict=True))
    data["parameters"] = {k:torch.stack([data[a][k] for a in AGES[:3]]).mean(0) for k in r.KEYS}
    return data


def old_action(label,x):
    if label=="commands":
        return np.mean([r.motor(archive()[a],x) for a in AGES[:3]],axis=0)
    return r.motor(archive()[label],x)


def arrived(x,tick):
    return x[17]<=1.-(tick-.5)/1500.


def action(label,x):
    if label in SWAPS:
        tick,next_age = SWAPS[label]
        label = next_age if arrived(x,tick) else "960"
    return old_action(label,x)


def same_prefix(reference,branch,tick):
    q,x,u = reference
    w,y,v = branch
    np.testing.assert_array_equal(w[:4*tick+1],q[:4*tick+1])
    np.testing.assert_array_equal(v[:tick],u[:tick])
    np.testing.assert_array_equal(y[:tick+1],x[:tick+1])
    assert not any(arrived(z,tick) for z in x[:tick])
    if len(y)>tick:
        assert arrived(y[tick],tick)


def check_native(method,row):
    assert method in AGES and row["skill"]=="race"
    with TemporaryDirectory() as tmp:
        src = Path(tmp)/"mean.pt"
        torch.save(archive()[method],src)
        expected = native.native((dict(r.card(),file=str(src)),12,"none",int(row["key"])))
    for metric in ("status","stop","success","prefix","trace","actions","hit","fall","sweep"):
        assert str(expected[metric])==str(row[metric]),(method,metric)


def practice(job):
    dest,key,task = job
    elapsed = process_time()
    rows = []
    data = {}
    for method in PATHS:
        row,pack = r.race(key,task,lambda x:action(method,x),record=True)
        if method=="960":
            ref = pack
        elif method in SWAPS:
            same_prefix(ref,pack,SWAPS[method][0])
        if method in ("960",*SWAPS):
            _,x,u = pack
            data[method] = np.concatenate((x,u),axis=1)
            assert data[method].shape==(row["steps"],419) and data[method].dtype==np.float32
        if key==TRAIN.start and task=="race" and method in AGES:
            check_native(method,row)
        rows.append(dict(method=method,**row))
    path = dest/f"{task}-{key}.npz"
    with path.open("xb") as f:
        np.savez_compressed(f,**data)
    return rows,sha(path),process_time()-elapsed


def jobs(quick):
    return [(s,k) for s in r.TASKS for k in (TRAIN[:1] if quick else TRAIN)]


def record(row):
    return int(row["success"]),int(row["prefix"]),int(row["stop"])


def rank(row):
    success,prefix,stop = record(row)
    return (-success,stop if success else -prefix)


def summary(table,label):
    rows = [record(w) for w in table]
    legal = sum(k for k,_,_ in rows)
    return dict(method=label,n=len(rows),legal=legal,prefix=sum(p for _,p,_ in rows),
                ticks=sum(t for ok,p,t in rows if ok),two=sum(p>=2 for _,p,_ in rows),
                failing_at_three=sum(p==2 for _,p,_ in rows),
                hit_after_two=sum(int(v["prefix"])==2 and int(v["hit"])>=0 for v in table),
                contact=sum(int(v["hit"])>=0 for v in table),fell=sum(int(v["fall"])>=0 for v in table),
                sensitive=sum(v["sweep"]=="overlap" for v in table))


def block(rows,task,key):
    ans = [v for v in rows if v["skill"]==task and int(v["key"])==key]
    assert tuple(w["method"] for w in ans)==PATHS
    return ans


def decision(rows,quick):
    batches = [block(rows,s,k) for s,k in jobs(quick)]
    assert len(rows)==len(batches)*len(PATHS)
    for v in rows:
        assert int(v["success"])==(v["status"]=="pass")
        assert int(v["prefix"]) in range(4) and len(v["trace"])==len(v["actions"])==64
    report = []
    for skill in (*r.TASKS,"both"):
        part = [group for group in batches if skill in ("both",group[0]["skill"])]
        summary_rows = [summary([s[i] for s in part],a) for i,a in enumerate(PATHS)]
        top = summary([min(s,key=rank) for s in part],"hindsight")
        report.extend(dict(skill=skill,**v) for v in [*summary_rows,top])
    def best(options):
        batch = [v for v in summary_rows if v["method"] in options]
        return min(batch,key=lambda v:(-v["legal"],-v["prefix"],v["ticks"]))
    win = best(SWAPS)
    selection = dict(checkpoint=best(AGES)["method"],fixed=best(PATHS)["method"],
                     exchange=win["method"],gain=win["legal"]-summary_rows[0]["legal"])
    selection["fit"] = not quick and selection["gain"]>=4
    return report,selection


def verify(root=DEST,quick=False,raw=False):
    doc = r.read(root/"receipt.json")
    assert doc["sources"]==sources() and doc["quick"]==quick
    for file,stamp in doc["files"].items():
        assert sha(root/file)==stamp
    table = r.rows(root/"attempts.csv")
    assert doc["steps"]==sum(int(v["steps"]) for v in table)
    assert doc["replayed"]==sum(int(v["steps"]) for v in table
                                if v["skill"]=="race" and int(v["key"])==TRAIN.start and v["method"] in AGES)
    report,selection = decision(table,quick)
    assert doc["selection"]==selection
    with TemporaryDirectory() as tmp:
        trial = Path(tmp)/"summary.csv"
        save(trial,report)
        assert trial.read_bytes()==(root/"summary.csv").read_bytes()
    expected = {f"{s}-{k}.npz" for s,k in jobs(quick)}
    assert set(doc["packs"])==expected
    if raw:
        for name in expected:
            assert sha(root/name)==doc["packs"][name]
    return selection


def collect(dest,workers,quick):
    t = monotonic()
    dest.mkdir(parents=True,exist_ok=False)
    joblist = [(dest,k,s) for s,k in jobs(quick)]
    records,cost,digests = [],0.,{}
    with get_context("fork").Pool(workers) as pool:
        for i,(rows,stamp,elapsed) in enumerate(pool.imap(practice,joblist),1):
            records.extend(rows)
            cost += elapsed
            _,key,task = joblist[i-1]
            digests[f"{task}-{key}.npz"] = stamp
            print(i,len(joblist),len(records),round(monotonic()-t,1),flush=True)
    report,choice = decision(records,quick)
    save(dest/"attempts.csv",records)
    save(dest/"summary.csv",report)
    doc = dict(sources=sources(),selection=choice,seconds=monotonic()-t,cpu=cost,
               quick=quick,workers=workers,packs=digests,
               files={p.name:sha(p) for p in sorted(dest.glob("*.csv"))},
               steps=sum(r["steps"] for r in records),replayed=sum(v["steps"] for v in records
                    if v["skill"]=="race" and v["key"]==TRAIN.start and v["method"] in AGES))
    (dest/"receipt.json").write_text(json.dumps(doc,indent=2)+"\n")
    return verify(dest,quick,True)


if __name__=="__main__":
    a = ArgumentParser()
    a.add_argument("--collect",type=Path)
    a.add_argument("--workers",type=int,default=2)
    a.add_argument("--quick",action="store_true")
    args = a.parse_args()
    print(collect(args.collect,args.workers,args.quick) if args.collect else verify())
