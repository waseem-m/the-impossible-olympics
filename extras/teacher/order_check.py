"""Fixed two-age component tests with paired physical states and all six bar orders."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
from functools import lru_cache
import gzip
from itertools import combinations
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic,process_time

import mujoco as mj
import numpy as np

from academy import environment as env, bell, umpire, examine
from academy.analysis import save
from academy.train import sha
from teacher import next_bar as n

RULE = n.HERE/"THREE_JUMPS.md"
PUBLIC = n.HERE/"evidence/order"
RESETS = range(439008,439032)
EXAMPLE = 105000005
SCRIPTS = {
    "first":(104,104,104),
    "last":(128,128,128),
    "middle":(104,128,104),
    "both":(104,128,128),
    "end":(104,104,128),
}
GATE = tuple(range(6))
QUICK = (439817,)


@lru_cache(None)
def weights():
    return n.actors(n.PUBLIC/"means.npz")["academy"]


def fixed(key,order,role):
    """Set only the physical order. Use the same state generator for every layout."""
    assert key in RESETS or key in QUICK or (key==EXAMPLE and order==EXAMPLE%6)
    phi = weights()
    ages = SCRIPTS[role]
    calls = []
    visible = False
    def actor(x):
        nonlocal visible
        if bool(x[22]) and not visible:
            assert len(calls)<3 and lane.body.next==len(calls)
            calls.append(lane.body.t)
        visible = bool(x[22])
        return n.outputs(phi[ages[max(0,len(calls)-1)]],x)

    code = 6*(key//6)+order
    lane = bell.Lane(actor,code)
    e = lane.body
    assert tuple(h for _,h in e.bars)==env.ORDERS[order]
    q0,v0 = env.start_state(key)
    mj.mj_resetData(e.model,e.data)
    e.data.qpos[:],e.data.qvel[:] = q0,v0
    mj.mj_forward(e.model,e.data)
    lane.initial = np.r_[q0,v0]
    e.trace[0] = q0
    lane.obs = e.obs()
    assert e.t==0 and not lane.obs[22] and e.next==0
    lane.advance(bell.END)
    q = lane.poses
    u = lane.actions[:e.t]
    assert np.isfinite(q).all() and len(q)==lane.result["stop"]+1
    cues = calls+[-1]*(3-len(calls))
    before = [n.fingerprint([q[:4*k+1],u[:k]]) if k>=0 else "" for k in cues]
    sweep,mm = "",""
    if lane.result["success"]:
        other = umpire.rebuild(e,q)
        assert len(other)==3 and all(r["jump"] and int(r["hit"])<0 for r in other)
        sweep,mm = examine.safety(e,q,lane.bars)
    row = dict(script=role,reset=key,permutation=order,
               heights="-".join(str(round(h*100)) for h in env.ORDERS[order]),
               initial=n.digest(lane.initial),**lane.result,actions=len(u),
               sweep=sweep,mm=mm,poses=n.digest(q),motors=n.digest(u))
    for i in range(3):
        row[f"signal{i+1}"] = cues[i]
        row[f"prior{i+1}"] = before[i]
    if key==EXAMPLE or order==key%6:
        assert code==key
    return row,lane


def sample():
    with gzip.open(n.PUBLIC/"runs.csv.gz","rt") as f:
        records = [r for r in csv.DictReader(f) if r["arm"]=="academy" and r["kind"]!="random"]
    best = min((r for r in records if int(r["success"])),key=lambda r:int(r["finish"]))
    assert int(best["key"])==EXAMPLE
    assert tuple(int(best["u"+str(i)]) for i in (1,2,3))==SCRIPTS["middle"]
    selected = {tuple(int(v[f"u{i}"]) for i in (1,2,3)):v for v in records if int(v["key"])==EXAMPLE}
    return {role:selected[ages] for role,ages in SCRIPTS.items()}


def common(a,b):
    """Signals reveal one height at a time. Until the first differing cue, physics must agree."""
    assert int(a["reset"])==int(b["reset"]) and a["initial"]==b["initial"]
    for j,(first,last) in enumerate(zip(SCRIPTS[a["script"]],SCRIPTS[b["script"]],strict=True)):
        if j==0 and first!=last:
            return
        assert a[f"signal{j+1}"]==b[f"signal{j+1}"] and a[f"prior{j+1}"]==b[f"prior{j+1}"]
        if int(a[f"signal{j+1}"])<0:
            assert a["poses"]==b["poses"] and a["motors"]==b["motors"]
            return
        if first!=last or env.ORDERS[int(a["permutation"])][j]!=env.ORDERS[int(b["permutation"])][j]:
            return
    assert a["poses"]==b["poses"] and a["motors"]==b["motors"]


def witness(v,ref):
    fields = "success prefix jumps status stop hit fall actions poses motors".split()
    for col in fields:
        assert str(v[col])==str(ref[col]),(col,v[col],ref[col])
    for i in (2,3):
        assert int(v[f"signal{i}"])==int(ref[f"cue{i}"])


def batch(key):
    start = process_time()
    group = []
    repeat = 0
    chosen = sample() if key==EXAMPLE else None
    for order in ((key%6,) if chosen else GATE):
        for role,script in SCRIPTS.items():
            row,lane = fixed(key,order,role)
            if chosen:
                witness(row,chosen[role])
            elif order==key%6:
                native = n.episode(weights(),key,script)
                witness(row,native)
                repeat += native["actions"]
            group.append(row)
    for a,b in combinations(group,2):
        common(a,b)
    return group,repeat,process_time()-start


def summary(rows):
    table = []
    for role in SCRIPTS:
        for position in (*GATE,"all"):
            cases = [r for r in rows if r["script"]==role and
                     (position=="all" or int(r["permutation"])==position)]
            prefix = [int(c["prefix"]) for c in cases]
            table.append(dict(script=role,order=position,heights=cases[0]["heights"] if position!="all" else "all",
                              n=len(cases),one=sum(v>=1 for v in prefix),two=sum(v>=2 for v in prefix),
                              three=sum(v>=3 for v in prefix),legal=sum(int(c["success"]) for c in cases),
                              fall_after=sum(int(c["prefix"])==3 and int(c["fall"])>=0 for c in cases),
                              late_after=sum(int(c["prefix"])==3 and c["status"]=="timeout" for c in cases),
                              touches=sum(int(c["hit"])>=0 for c in cases),
                              sensitive=sum(c["sweep"]=="overlap" for c in cases)))
    return table


def paired(rows):
    groups = defaultdict(dict)
    for row in rows:
        groups[int(row["reset"]),int(row["permutation"])][row["script"]] = int(row["success"])
    answers = []
    for key in dict.fromkeys(k for k,_ in groups):
        mid = np.array([groups[key,j]["middle"] for j in GATE])
        for other in ("first","both"):
            x = np.array([groups[key,j][other] for j in GATE])
            answers.append(dict(reset=key,comparison=other,relay=int(sum(mid)),control=int(sum(x)),
                                win=int(sum(mid>x)),lose=int(sum(mid<x)),tie=int(sum(mid==x))))
    return answers


def identity():
    return dict(main=sha(Path(__file__)),rule=sha(RULE),source=sha(n.PUBLIC/"receipt.json"),
                versions=n.sources())


def produce(folder,workers,quick):
    folder.mkdir(parents=True,exist_ok=False)
    start = monotonic()
    keys = QUICK if quick else RESETS
    readings,extra,cpu = [],0,0.
    demo,_,cost = batch(EXAMPLE)
    with get_context("fork").Pool(workers) as pool:
        for ix,(part,data,expense) in enumerate(pool.imap(batch,keys),1):
            readings.extend(part)
            extra += data
            cpu += expense
            print(ix,len(keys),len(readings),round(monotonic()-start,1),flush=True)
    save(folder/"cases.csv",readings)
    save(folder/"example.csv",demo)
    save(folder/"summary.csv",summary(readings))
    save(folder/"paired.csv",paired(readings))
    receipt = dict(code=identity(),quick=quick,workers=workers,elapsed=monotonic()-start,cpu=cost+cpu,
                   repeated=extra,example=sum(v["actions"] for v in demo),cases=sum(v["actions"] for v in readings),
                   files={p.name:sha(p) for p in sorted(folder.iterdir())})
    (folder/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")


def verify(folder=PUBLIC,quick=False):
    doc = json.loads((folder/"receipt.json").read_text())
    assert doc["code"]==identity() and doc["quick"]==quick
    assert all(sha(folder/f)==h for f,h in doc["files"].items())
    reference = sample()
    demo = n.rows(folder/"example.csv")
    data = n.rows(folder/"cases.csv")
    for row,role in zip(demo,SCRIPTS,strict=True):
        assert row["script"]==role and int(row["reset"])==EXAMPLE
        witness(row,reference[role])
    assert doc["example"]==sum(int(v["actions"]) for v in demo)
    keys = QUICK if quick else RESETS
    assert [(int(r["reset"]),int(r["permutation"]),r["script"]) for r in data]==[
        (k,j,v) for k in keys for j in GATE for v in SCRIPTS]
    assert doc["cases"]==sum(int(r["actions"]) for r in data)
    assert doc["repeated"]==sum(int(r["actions"]) for r in data if int(r["reset"])%6==int(r["permutation"]))
    for key in keys:
        subset = [v for v in data if int(v["reset"])==key]
        assert all(v["initial"]==n.digest(np.concatenate(env.start_state(key))) for v in subset)
        for a,b in combinations(subset,2):
            common(a,b)
    for name,rows in (("summary",summary(data)),("paired",paired(data))):
        assert n.rows(folder/f"{name}.csv")==[{k:str(v) for k,v in r.items()} for r in rows]
    print("Verified",len(data),"trials,",len(keys)*5,"controls and 5 exhibition traces")
    if not quick:
        for row in summary(data):
            if row["order"]=="all":
                print(row)


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--run",type=Path)
    p.add_argument("--quick",action="store_true")
    p.add_argument("--workers",type=int,default=2)
    args = p.parse_args()
    if args.run:
        produce(args.run,args.workers,args.quick)
    verify(args.run or PUBLIC,args.quick)
