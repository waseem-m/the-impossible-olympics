"""Prespecified screening of anticipation, with exact time marginals in the shuffled control."""
from argparse import ArgumentParser
import csv
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import numpy as np

from response import engine as e
from practice import sha

RULE = e.HERE/"PILOT.md"
PILOT = range(377000,377048)
PERMUTE = 57019
NAMES = ("responsive","permuted")


def write(dest,items):
    with dest.open("x") as f:
        writer = csv.DictWriter(f,fieldnames=items[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)


def read(dest):
    with dest.open() as f:
        return list(csv.DictReader(f))


def provenance(rule):
    return dict(method=sha(Path(__file__)),race=sha(Path(e.__file__)),rules=sha(rule),
                opponent=e.IDENTITY,athlete=e.ACTOR,common=e.COMMON,checks=e.CHECKS)


def plans(keys=tuple(PILOT),seeds=(7101,)):
    return [(e.OPPONENTS[i%2],seeds[(i//2)%len(seeds)],k) for i,k in enumerate(keys)]


def jobs(sources,seed):
    times = [int(m["slot"]) for m in sources]
    indices = np.random.default_rng(seed).permutation(len(times))
    return [(name,int(row["key"]),times[j]) for name,order in zip(NAMES,(range(len(times)),indices),strict=True)
            for j,row in zip(order,sources,strict=True)]


def collect(dest,plan,rng,rule,workers):
    start = monotonic()
    dest.mkdir(parents=True,exist_ok=False)
    cpu = 0.
    assignments,results,inputs = [],[],[]
    e.authority()
    with get_context("fork").Pool(workers) as pool:
        for row,cost in pool.imap(e.assignment,plan):
            assignments.append(row)
            cpu += cost
        write(dest/"attacks.csv",assignments)
        requests = jobs(assignments,rng)
        for i,(rows,x,cost) in enumerate(pool.imap(e.variants,requests),1):
            results.extend(rows)
            inputs.append(x)
            cpu += cost
            if i%12==0 or i==len(requests):
                print(i,len(requests),round(monotonic()-start,1),flush=True)
    write(dest/"responses.csv",results)
    with (dest/"readings.npz").open("xb") as f:
        np.savez_compressed(f,inputs=np.stack(inputs))
    doc = dict(sources=provenance(rule),cpu=cpu,elapsed=monotonic()-start,workers=workers,
               completed=len(results),rng=rng,sources_run=len(plan),decisions=sum(v["stop"] for v in results),
               files={p.name:sha(p) for p in sorted(dest.iterdir())})
    with (dest/"receipt.json").open("x") as f:
        json.dump(doc,f,indent=2)
        f.write("\n")


def inspect(dest,plan,rng,rule):
    proof = json.loads((dest/"receipt.json").read_text())
    assert proof["sources"]==provenance(rule) and proof["rng"]==rng
    assert all(sha(dest/name)==v for name,v in proof["files"].items())
    attack = read(dest/"attacks.csv")
    rows = read(dest/"responses.csv")
    assert len(rows)==len(attack)*2*len(e.LAGS)==proof["completed"]
    assert len(plan)==len(attack)==proof["sources_run"]
    assert len(set(r[2] for r in plan))==len(plan)
    assert proof["decisions"]==sum(int(v["stop"]) for v in rows)
    for row,(method,seed,key) in zip(attack,plan,strict=True):
        assert (row["method"],int(row["seed"]),int(row["key"]))==(method,seed,key)
        assert int(row["slot"]) in range(e.t.COUNT)
    with np.load(dest/"readings.npz",allow_pickle=False) as z:
        x = z["inputs"]
    assert x.shape==(2*len(plan),18) and x.dtype==np.float32 and np.isfinite(x).all()
    reference = {int(m["key"]):m for m in attack}
    paired = {}
    for i,(kind,key,j) in enumerate(jobs(attack,rng)):
        batch = rows[i*len(e.LAGS):(i+1)*len(e.LAGS)]
        if kind==NAMES[0]:
            assert all(batch[0][k]==reference[key][k] for k in ("slot","trace","metres","recovery"))
        assert len({a["before"] for a in batch})==1
        assert len(bytes.fromhex(batch[0]["before"]))==32
        for v,lag in zip(batch,e.LAGS,strict=True):
            assert (v["kind"],int(v["key"]),int(v["slot"]),int(v["planned"]))==(kind,key,j,lag)
            assert len(bytes.fromhex(v["trace"]))==32
            stop,when = int(v["stop"]),int(e.t.TIMES[j])
            assert 0<stop<=e.t.END and int(v["alive"]) in (0,1)
            assert not int(v["alive"]) or stop==e.t.END
            assert int(v["lag"])==(lag if stop>when else -1)
            assert int(v["masked"])==max(0,min(stop-when,lag))
            assert int(v["weak"])==max(0,min(stop-when-e.t.DELAY,e.t.DURATION))
            assert float(v["recovery"])==float(v["b2"])-float(v["b"])
            assert np.isfinite(float(v["metres"]))
            if stop<=when:
                assert not x[i].any()
            assert paired.setdefault((key,j,lag),v["trace"])==v["trace"]
    steps = sum(int(r["stop"]) for r in rows[:len(attack)*len(e.LAGS):len(e.LAGS)])
    print(len(attack),"opponent runs,",steps,"steps plus",len(rows),"responses,",proof["decisions"],"steps")
    shape = (2,len(plan),len(e.LAGS))
    arrays = {k:np.asarray([float(v[k]) for v in rows]).reshape(shape)
              for k in ("metres","alive","recovery","stop","weak","slot","lag")}
    return x.reshape(2,len(plan),18),arrays


def results(data):
    report = []
    for i,kind in enumerate(NAMES):
        dist = data["metres"][i]
        best = int(dist.mean(axis=0).argmax())
        gain = float(dist[:,best].mean()-dist[:,0].mean())
        room = float(dist.max(axis=1).mean()-dist[:,best].mean())
        if i==0:
            expand = gain>=3. or room>=3.
        for m in (*range(len(e.LAGS)),None):
            j = dist.argmax(axis=1) if m is None else np.full(len(dist),m)
            vals = {k:float(data[k][i,np.arange(len(j)),j].mean()) for k in ("metres","alive","recovery")}
            report.append(dict(kind=kind,delay=e.LAGS[m]/e.t.HZ if m is not None else "oracle",
                               **vals,best_fixed=int(m==best),n=len(j)))
        print(kind,"best",e.LAGS[best]/e.t.HZ,"s, improvement",round(gain,3),"oracle margin",round(room,3))
    return report,expand


def run(dest,execute,workers,tiny):
    plan = plans(range(378802,378804) if tiny else PILOT)
    if execute:
        collect(dest,plan,PERMUTE,RULE,workers)
    _,data = inspect(dest,plan,PERMUTE,RULE)
    rows,qualifies = results(data)
    if execute:
        write(dest/"summary.csv",rows)
    assert read(dest/"summary.csv")==[{k:str(x) for k,x in row.items()} for row in rows]
    print("Screen passed",qualifies,"engineering check" if tiny else "pilot")


if __name__=="__main__":
    a = ArgumentParser()
    a.add_argument("dest",type=Path)
    a.add_argument("--run",action="store_true")
    a.add_argument("--workers",type=int,default=2)
    a.add_argument("--quick",action="store_true")
    args = a.parse_args()
    run(args.dest,args.run,args.workers,args.quick)
