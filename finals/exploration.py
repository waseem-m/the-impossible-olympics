"""Controlled starting spread and sampled versus deterministic deployment."""
from multiprocessing import get_context
import argparse

import numpy as np
import torch as th

from arena import Race
from protocol import DATA, courses, starts, SEEDS
from batch import jobs, train_job, validate_job, read, records, score, dump, instantiate, location
from results import table, avg, reduce_rows, profile

SPREADS=(-1.5,-.5,0.)


def arms():
    for original in jobs("compare"):
        if original["method"]!="PPO":
            continue
        for z in SPREADS:
            if z==-.5:
                yield original
            else:
                path=location("noise",original["seed"],"Jolt",f"log{z:g}")
                yield dict(original,path=path,explore=z)


def sample(job):
    d=job["path"]
    p=instantiate(d,512)
    if not (d/"sampled.csv").exists():
        e=Race()
        out=[]
        with th.no_grad():
            for start,a,b in starts("compare"):
                for key,tape in courses(a,b):
                    # Common independent standard Gaussians. One sequence per start and track.
                    generator=th.Generator().manual_seed(88000000+start*1000+int(key))
                    noises=th.randn(256,6,generator=generator)
                    o,_=e.reset(seed=start,options=dict(tape=tape))
                    for eps in noises:
                        dist=p.get_distribution(th.from_numpy(o)[None]).distribution
                        cmd=(dist.mean[0]+eps*dist.stddev[0]).clamp(-1,1).numpy()
                        o,_,end,_,_=e.step(cmd)
                    assert end and np.isfinite(e.last[2])
                    out.append(dict(start=start,track=key,metres=e.last[2]))
        e.close()
        dump(d/"sampled.csv",out)
    cfg=read(d/"config.json")
    raw=records(d/"sampled.csv")
    assert len(raw)==100
    sample_m=np.mean([avg([r for r in raw if (r["track"][0]==r["track"][1])==v],"metres") for v in (True,False)])
    curve=records(d/"metrics.csv")
    def sat(rows):
        return np.mean([avg(rows,f"s{i}") for i in range(6)])
    det=score(d,512)["score"]
    return dict(seed=job["seed"],log_std=cfg["log_std"][0],early=avg(curve[:32],"std"),
                late=avg(curve[-32:],"std"),sat_early=sat(curve[:32]),sat_late=sat(curve[-32:]),
                deterministic=det,sampled=sample_m,det_minus_sample=det-sample_m)


def check_arms(tasks):
    for seed in SEEDS["compare"]:
        matched=[r["path"] for r in tasks if r["seed"]==seed]
        assert len(matched)==3
        for k in ("poses","initial_worlds","worlds"):
            assert len({read(d/"done.json")[k] for d in matched})==1
        weights=[th.load(d/"0.pt",weights_only=True) for d in matched]
        for k in weights[0]:
            if k=="log_std":
                assert all((state[k]==s).all() for state,s in zip(weights,SPREADS))
            else:
                assert all(th.equal(weights[0][k],state[k]) for state in weights)


def summarize(rows):
    for r in rows:
        base=next(x for x in rows if x["seed"]==r["seed"] and x["log_std"]==-.5)
        r["vs_control"]=r["deterministic"]-base["deterministic"]
    table("noise_seed",rows)
    cols=list(rows[0])[2:]
    table("noise_spread",profile(rows,["log_std"],cols))
    out=table("noise",reduce_rows(rows,["log_std"],cols))
    for r in out:
        print(r)


def main(workers):
    tasks=list(arms())
    extra=[t for t in tasks if "explore" in t]
    with get_context("fork").Pool(workers) as pool:
        assert all(list(pool.imap_unordered(train_job,extra)))
        pool.map(validate_job,[(task["path"],"compare",(0,64,128,256,384,512)) for task in extra])
        check_arms(tasks)
        summarize(pool.map(sample,tasks))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("-j",type=int,default=6)
    main(p.parse_args().j)
