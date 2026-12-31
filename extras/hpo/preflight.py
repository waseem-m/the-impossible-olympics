"""Preserve exact-restart proofs and measure safe aggregate CPU throughput."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from archive_store import artifacts
from hpo import design
from hpo.fit import fit
from hpo.score import evaluate, stress_run
from refinement.evaluation import records
from tier1.common import of_state, read, save, sha, stamp
from tier1_improvement.earth_extensions import equal


def job(family,method,seed,parents, **changes):
    return dict(family=family,method=method,seed=seed,cfg=design.recipe(family,**changes),
        parent=parents["Switch"] if family=="switch" else parents["horizon/wide/1536"] if family=="wide" else None)


def execute(args):
    path,spec,updates=args
    path.mkdir()
    save(path/"job.json",spec)
    cfg=spec["cfg"]
    n=cfg["steps"]*cfg["lanes"]*updates
    start=monotonic()
    fit(path,n,1e20,path/"pause")
    return dict(family=spec["family"],n=n,seconds=monotonic()-start,
                packet=(path/f"state-{n}.pt").stat().st_size)


def exact(path,spec):
    path.mkdir()
    for label in ("split","whole"):
        (path/label).mkdir()
        save(path/label/"job.json",spec)
    n=spec["cfg"]["steps"]*spec["cfg"]["lanes"]
    fit(path/"split",n,1e20,path/"pause")
    fit(path/"split",2*n,1e20,path/"pause")
    fit(path/"whole",2*n,1e20,path/"pause")
    a,b=[torch.load(path/p/f"state-{2*n}.pt",weights_only=False) for p in ("split","whole")]
    for key in ("policy","optimizer","torch","random","age","updates"):
        assert equal(a[key],b[key]),(spec["family"],key)
    np.testing.assert_array_equal(a["numpy"][1],b["numpy"][1])
    assert a["numpy"][0]==b["numpy"][0] and a["numpy"][2:]==b["numpy"][2:]
    for x,y in zip(a["physics"],b["physics"],strict=True):
        np.testing.assert_array_equal(x,y)
    np.testing.assert_array_equal(a["obs"],b["obs"])
    np.testing.assert_array_equal(a["starts"],b["starts"])
    if a["stats"] is not None:
        for field in ("mean","var","count"):
            np.testing.assert_array_equal(getattr(a["stats"],field),getattr(b["stats"],field))
    weights=path/"split"/f"policy-{2*n}.pt"
    old=design.PANEL["dev"]
    try:
        design.PANEL["dev"]=old[:1]
        rows=evaluate(spec["family"],spec["cfg"],spec["parent"],weights,"dev")
    finally:
        design.PANEL["dev"]=old
    return dict(family=spec["family"],method=spec["method"],weights=sha(weights),scored=len(rows),
                exact=of_state(a["policy"]))


def main(local, namespace, reuse):
    local.mkdir(parents=True,exist_ok=True)
    out=artifacts(namespace)
    out.mkdir()
    parents=records(design.FROZEN)
    args=[job(f,m,design.SEEDS[0],parents,obs_norm=(m=="T6")) for f in design.METHODS for m in design.METHODS[f]]
    prior = read(reuse) if reuse else None
    proof = prior["parity"] if prior else [exact(out/f"parity-{a['family']}-{a['method']}",a) for a in args]
    assert {(a["family"],a["method"]) for a in args}=={(p["family"],p["method"]) for p in proof}
    representatives=[next(a for a in args if a["family"]==f) for f in design.BASE]
    timings=[]
    rates={}
    best=None
    for width in (4,8,12):
        names=[representatives[i%len(representatives)] for i in range(width)]
        cohort=out/f"workers-{width}"
        cohort.mkdir()
        started=monotonic()
        with ProcessPoolExecutor(width,mp_context=get_context("spawn")) as p:
            rows=list(p.map(execute,[(cohort/str(i),spec,12) for i,spec in enumerate(names)]))
        elapsed=monotonic()-started
        aggregate=sum(r["n"] for r in rows)/elapsed
        timings.append(dict(workers=width,seconds=elapsed,aggregate=aggregate,results=rows))
        if best is None or aggregate>=1.15*best["aggregate"]:
            best=timings[-1]
            from statistics import median
            rates={f:median(r["n"]/r["seconds"] for r in rows if r["family"]==f)
                   for f in {r["family"] for r in rows}}
    result=dict(when=stamp(),parity=proof,reused_validation=sha(reuse) if reuse else None,
                throughput=timings,workers=best["workers"],rates=rates,
                largest_packet=max(r["packet"] for t in timings for r in t["results"]))
    save(out/"preflight.json",result)
    save(local/"preflight.json",result,replace=True)
    print(result["workers"],result["rates"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("local",type=Path)
    p.add_argument("--namespace",default="deadline-ppo-hpo-preflight-v3")
    p.add_argument("--reuse-parity",type=Path)
    a=p.parse_args()
    main(a.local,a.namespace,a.reuse_parity)
