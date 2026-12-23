"""Score a past-only recovery exercise. Keep the original controls and double failures."""
import argparse
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, process_time

import numpy as np

from academy.analysis import save
from academy.train import sha
from teacher import last_bar as b, relay as r

OUT = r.HERE/"evidence/last-exam"
FITS = ("fixed-fit","hindsight-fit","success-fit","uniform-fit")


def grade(left,right):
    a,p,i = b.record(left)
    c,q,j = b.record(right)
    if a and c:
        return "tie" if i==j else "win" if i<j else "loss"
    if not (a or c):
        return "both_failed"
    return "win" if a else "loss"


def duels(table,options):
    pairs = []
    for agent in options:
        for ref in options:
            if ref==agent:
                continue
            a = [r for r in table if r["method"]==agent]
            c = [r for r in table if r["method"]==ref]
            assert [(r["key"],r["skill"]) for r in a]==[(r["key"],r["skill"]) for r in c]
            tags = [grade(u,v) for u,v in zip(a,c,strict=True)]
            delta = [2*(int(v["stop"])-int(u["stop"])) for u,v in zip(a,c,strict=True)
                     if int(u["success"]) and int(v["success"])]
            pairs.append(dict(method=agent,opponent=ref,n=len(a),
                              win=tags.count("win"),loss=tags.count("loss"),tie=tags.count("tie"),
                              both_failed=tags.count("both_failed"),both_legal=len(delta),
                              median_ms_saved=np.median(delta) if delta else None))
    return pairs


def options(choice):
    assert choice["exchange"] in b.SWAPS
    return (*b.STATIC,choice["exchange"],*(FITS if choice["fit"] else ()))


def evidence(selection):
    used = dict(code=sha(Path(__file__)),pilot=sha(b.DEST/"receipt.json"),source=b.sources())
    assert not selection["fit"], "The locked screen did not qualify for fitting."
    return used


def heat(job):
    selection,s,k = job
    tick = b.SWAPS[selection["exchange"]][0]
    start = process_time()
    methods = options(selection)
    scores = []
    assert not selection["fit"]
    for label in methods:
        row,pack = r.race(k,s,lambda x:b.action(label,x),record=True)
        if label=="960":
            ref = pack
        if label not in b.STATIC:
            b.same_prefix(ref,pack,tick)
        scores.append(dict(method=label,**row))
    return scores,process_time()-start


def tables(trials,choice,quick=False):
    arms = options(choice)
    expected = [(s,k,label) for s in r.TASKS for k in (b.TEST[:1] if quick else b.TEST) for label in arms]
    assert expected==[(v["skill"],int(v["key"]),v["method"]) for v in trials]
    for row in trials:
        assert int(row["success"])==(row["status"]=="pass")
        assert 0<=int(row["prefix"])<=3
        if int(row["success"]):
            assert int(row["prefix"])==3 and int(row["hit"])==-1 and int(row["fall"])==-1
    figures,pairs = [],[]
    for scope in (*r.TASKS,"both"):
        subset = [v for v in trials if scope in (v["skill"],"both")]
        figures.extend(dict(skill=scope,**b.summary([v for v in subset if v["method"]==m],m)) for m in arms)
        pairs.extend(dict(skill=scope,**row) for row in duels(subset,arms))
    def legal(label):
        entry, = [s for s in figures if s["skill"]=="both" and s["method"]==label]
        return entry["legal"]
    advance = []
    for label in arms:
        row, = [s for s in pairs if s["skill"]=="both" and s["method"]==label
                and s["opponent"]==choice["exchange"]] if label!=choice["exchange"] else [dict(win=0,loss=0)]
        margin = legal(label)-legal(choice["checkpoint"])
        go = margin>=4 and row["win"]>row["loss"] if label in FITS else (label not in b.AGES and margin>=8)
        advance.append(dict(method=label,reference=choice["checkpoint"],extra_finishes=margin,
                            vs_exchange=row["win"]-row["loss"],advance=int(go and not quick)))
    return dict(summary=figures,paired=pairs,followup=advance)


def check(root=OUT,quick=False):
    choice = b.verify()
    receipt = r.read(root/"receipt.json")
    assert receipt["selection"]==choice and receipt["sources"]==evidence(choice)
    assert receipt["quick"]==quick
    assert all(sha(root/k)==s for k,s in receipt["files"].items())
    data = r.rows(root/"exam.csv")
    assert receipt["steps"]==sum(int(v["steps"]) for v in data)
    scores = tables(data,choice,quick)
    with TemporaryDirectory() as tmp:
        for name,stats in scores.items():
            p = Path(tmp)/(name+".csv")
            save(p,stats)
            assert p.read_bytes()==(root/p.name).read_bytes()
    print("Verified",len(data),"new development races")
    print((root/"followup.csv").read_text())


def run(dest,workers,quick):
    start = monotonic()
    choice = b.verify()
    jobs = [(choice,s,k) for s in r.TASKS for k in (b.TEST[:1] if quick else b.TEST)]
    dest.mkdir(parents=True,exist_ok=False)
    rows = []
    cpu = 0.
    with get_context("fork").Pool(workers) as pool:
        for i,(batch,seconds) in enumerate(pool.imap(heat,jobs),1):
            rows.extend(batch)
            cpu += seconds
            if i%4==0 or i==len(jobs):
                print(i,len(jobs),len(rows),round(monotonic()-start,1),flush=True)
    save(dest/"exam.csv",rows)
    for name,stats in tables(rows,choice,quick).items():
        save(dest/(name+".csv"),stats)
    receipt = dict(sources=evidence(choice),selection=choice,workers=workers,quick=quick,
                   cpu=cpu,elapsed=monotonic()-start,steps=sum(r["steps"] for r in rows),
                   files={p.name:sha(p) for p in sorted(dest.glob("*.csv"))})
    (dest/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run",type=Path)
    p.add_argument("--quick",action="store_true")
    p.add_argument("--workers",type=int,default=2)
    a = p.parse_args()
    if a.run:
        run(a.run,a.workers,a.quick)
    check(a.run or OUT,a.quick)
