"""Paired, one-setting-at-a-time PPO controls. See design/PPO_COMPONENTS.md."""
from multiprocessing import get_context
import argparse
import numpy as np

from batch import train_job, read, records, score, validate_job, jobs
from learning import COMPONENTS
from protocol import DATA, SEEDS, check
from results import table, avg, profile


def variants():
    return [k for k in COMPONENTS if k is not None]


def jobs_and_controls():
    for cfg in jobs("compare"):
        if cfg["method"]!="PPO":
            continue
        assert cfg["width"]==.1 and cfg["rate"]==.0003
        assert cfg["until"]==512 and cfg["camp"]=="Jolt" and cfg["resume"] is None
        assert (cfg["path"]/"done.json").is_file()
        yield cfg
        for component in variants():
            folder=DATA/"components"/component/cfg["path"].name
            yield dict(cfg,path=folder,width=.2 if component=="wide" else .1,component=component)


def verify_first(sample,reference,lam):
    for k in ("r","obs","z","lp","w","v"):
        np.testing.assert_array_equal(sample[k],reference[k])
    r=sample["r"].astype(float)
    v=sample["v"].astype(float)
    if lam==0.:
        expected=r+np.r_[v[1:],0]-v
    elif lam==1.:
        expected=np.cumsum(r[::-1])[::-1]-v
    else:
        assert lam==.95
        expected=reference["adv"]
    np.testing.assert_allclose(sample["adv"],expected,rtol=2.e-5,atol=1.e-5)


def summarize(rows):
    report=[]
    control={job["seed"]:job["path"] for job in rows if "component" not in job}
    for job in rows:
        path=job["path"]
        orig=control[job["seed"]]
        cfg=read(path/"config.json")
        assert cfg.get("component")==job.get("component")
        epochs,lam=COMPONENTS[cfg.get("component")]
        assert cfg["init"]==read(orig/"config.json")["init"]
        assert cfg["n_epochs"]==epochs and cfg["gae_lambda"]==lam and cfg["width"]==job["width"]
        a,b=read(path/"done.json"),read(orig/"done.json")
        for k in ("poses","worlds","initial_worlds","rounds"):
            assert a[k]==b[k]
        with np.load(path/"sample.npz") as first,np.load(orig/"sample.npz") as ref:
            verify_first(first,ref,lam)
        val=score(path,512)
        log=records(path/"metrics.csv")
        assert len(log)==512 and int(log[-1]["optimizer"])==epochs*12*512
        report.append(dict(seed=job["seed"],variant=cfg.get("component","reference"),
             **val,paired=val["score"]-score(orig,512)["score"],lam=lam,passes=epochs,width=cfg["width"],
             cpu=a["cpu"],wall=a["wall"],updates=epochs*12*512,
             exceedance=avg(log[-32:],"ratio_clip")))
    assert len(report)==len(SEEDS["compare"])*len(COMPONENTS)
    fields=["fixed","changed","score","paired","exceedance","inverted_s","bounded","cpu","wall","updates"]
    table("components_seed",report)
    stats=table("components_summary",profile(report,["variant"],fields))
    for r in stats:
        if r["metric"]=="paired":
            print(r["variant"],"mean difference",round(r["mean"],3),"higher on",r["positive"],"of",r["n"])


def main(workers):
    check()
    rows=list(jobs_and_controls())
    pending=[r for r in rows if "component" in r]
    with get_context("fork").Pool(workers) as pool:
        assert all(list(pool.imap_unordered(train_job,pending)))
        pool.map(validate_job,[(job["path"],"compare",[512]) for job in pending])
    summarize(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("-j",type=int,default=5)
    main(p.parse_args().j)
