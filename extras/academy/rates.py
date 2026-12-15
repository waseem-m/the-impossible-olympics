"""Repeat an identical subset of blocks at the alternate rate. Never select a new policy."""
import argparse
from itertools import product
from multiprocessing import get_context
import json

import numpy as np
from academy.analysis import Review,save,mean
from academy.examine import HOME,OUT,ARMS,SEEDS,PASSKEYS,examine
from academy.train import sha
from academy.checks import audit,read


def compare(group,other,slots,seeds):
    for s,a in product(seeds,ARMS):
        low,high = [(OUT/g/f"{a}-{s}") for g in (group,other)]
        meta,alt = [json.loads((d/"setup.json").read_text()) for d in (low,high)]
        for k in ("initial","settings","order","model","source","xml","torch","sb3","mujoco"):
            assert meta[k]==alt[k],(s,a,k)
        assert len(meta["order"])==slots
        for m,rate in ((meta,.00022),(alt,.00034)):
            assert m["options"]["lr"]==rate and m["options"]["version"]==2
        allowed = {"lr","group","workers","seeds"}
        assert all(alt["options"][k]==v for k,v in meta["options"].items() if k not in allowed)


def series(d):
    return dict(legal=mean([int(r["success"]) for r in d]),
                prefix=mean([int(r["prefix"]) for r in d]),
                hits=mean([int(r["hit"])>=0 for r in d]),falls=mean([int(r["fall"])>=0 for r in d]))


def unpack(rows,seeds,keys):
    assert len(rows)==len(ARMS)*len(seeds)*len(keys)
    out = {}
    for s,a in product(seeds,ARMS):
        block = [r for r in rows if r["arm"]==a and int(r["seed"])==s]
        assert all(r["skill"]=="race" for r in block)
        assert [int(r["key"]) for r in block]==list(keys)
        out[a,s] = series(block)
    return out


def paired(primary,alternate,seeds):
    out = []
    for s,a in product(seeds,ARMS):
        for metric in ("legal","prefix","hits","falls"):
            x,y = primary[a,s][metric],alternate[a,s][metric]
            base,later = primary["direct",s][metric],alternate["direct",s][metric]
            out.append(dict(seed=s,arm=a,metric=metric,common=x,other=y,
                            change=y-x,vs_direct=x-base,other_vs_direct=y-later,
                            difference_of_differences=(y-later)-(x-base)))
    return out


def study(n,workers):
    seeds = SEEDS[:n]
    assert n in (2,4)
    name = "sensitivity"
    compare("confirm",name,384,seeds)
    trial = Review(OUT/"confirm.npz")
    assert trial.seeds==list(SEEDS)
    dst = OUT/"rate-test"
    dst.mkdir()
    audit(name,seeds,384)
    primary = {(a,s):series(trial.blocks[s,a,128,"race"]) for s,a in product(seeds,ARMS)}
    jobs = [(OUT/name/f"{a}-{s}"/"384.pt",a,128,"race",key) for s,a,key in product(seeds,ARMS,PASSKEYS)]
    rows = []
    with get_context("fork").Pool(workers) as pool:
        for job,r in zip(jobs,pool.imap(examine,jobs,chunksize=12),strict=True):
            p,a,u,t,k = job
            s = int(p.parent.name.rsplit("-",1)[-1])
            assert (a,u,t,k)==(r["arm"],r["unit"],r["skill"],r["key"])
            rows.append(dict(seed=s,**r))
    table = paired(primary,unpack(rows,seeds,PASSKEYS),seeds)
    save(dst/"starts.csv",rows)
    save(dst/"paired.csv",table)
    meta = dict(count=len(rows),seeds=seeds,actors=sha(OUT/"sensitivity-ledger.csv"),
                source=sha(HOME/"rates.py"),primary=sha(OUT/"confirm.npz"),
                tables={p.name:sha(p) for p in sorted(dst.glob("*.csv"))})
    (dst/"proof.json").write_text(json.dumps(meta,indent=2))
    for a in ARMS:
        d = [r for r in table if r["arm"]==a and r["metric"]=="legal"]
        print(a,"low / high",mean([r["common"] for r in d]),mean([r["other"] for r in d]))


def check():
    seeds = (3201,3202)
    compare("rate22","rate34",128,seeds)
    x,y = [unpack(read(OUT/(name+".csv")),seeds,range(321000,321024)) for name in ("eval22","eval34")]
    z = paired(x,y,seeds)
    assert len(z)==7*4*2
    for r in z:
        assert np.isclose(r["difference_of_differences"],r["other_vs_direct"]-r["vs_direct"])
    d = [r for r in z if r["arm"]=="direct" and r["metric"]=="legal"]
    assert sum(r["common"] for r in d)==0 and sum(r["other"] for r in d)==4/24
    print("Pilot rates validated",len(z),"paired measurements")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--blocks",type=int,default=4,choices=(2,4))
    p.add_argument("--workers",type=int,default=12)
    a = p.parse_args()
    if a.pilot:
        check()
    else:
        study(a.blocks,a.workers)
