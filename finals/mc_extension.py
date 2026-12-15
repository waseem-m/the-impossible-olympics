"""Higher Monte Carlo rates and an entirely fresh test, separate from all prior tables."""
import argparse
from multiprocessing import get_context
import numpy as np

from batch import jobs, read, records, score, train_job, validate_job, verify_trials, write_json
from protocol import DATA, GRIDS, ROOT, SEEDS, TIMING, starts, check, digest
from results import table, profile

EXTRA=(.006,.01,.03)
MC=("MC","Baseline")
FRESH=tuple(73409+37*i for i in range(5))
BASE=DATA/"mc_extension"


def bank():
    rng=np.random.default_rng([2143704,938000])
    rows=[]
    for i in range(12):
        a=rng.integers(69,89) if i%2 else rng.integers(48,69)
        b=rng.integers(165,185) if i%4>=2 else rng.integers(144,165)
        rows.append((938000+i,int(a),int(b)))
    return rows


def outer(method,seed,rate,phase):
    is_test=phase=="check"
    assert phase=="screen" or is_test
    if method=="PPO":
        assert is_test and rate==.0003
    return dict(path=BASE/phase/(method+"_"+str(rate))/str(seed),camp="Jolt",seed=seed,
        method=method,rate=rate,width=.1 if method=="PPO" else None,until=512 if is_test else 256)


def run(workers,tasks,keys):
    with get_context("fork").Pool(workers) as pool:
        statuses=list(pool.imap(train_job,tasks))
        completed=[j for j,ok in zip(tasks,statuses) if ok]
        if not all(statuses):
            # A reported numerical issue must be confirmed before excluding anything.
            for j,ok in zip(tasks,statuses):
                if not ok:
                    print("Inspect failure",j["path"],flush=True)
            raise RuntimeError("Trials incomplete. Diagnose each log before proceeding.")
        pool.map(validate_job,[(job["path"],keys,[job["until"]]) for job in completed])
    for trial in tasks:
        path=trial["path"]
        cfg=read(path/"config.json")
        assert all(cfg[k]==trial[k] for k in ("rate","seed","method","width","camp"))
        v=records(path/("val%d.csv"%trial["until"]))
        assert {(int(r["start"]),int(r["a"]),int(r["b"])) for r in v}==set(keys)
        assert len(v)==10*len(keys)


def choose(screen):
    chosen={"PPO":.0003}
    summary=[]
    for method in MC:
        scores=[]
        for rate in tuple(r for r,_ in GRIDS[method])+EXTRA:
            rows=[row for row in screen if row["method"]==method and row["rate"]==rate]
            assert sorted(row["seed"] for row in rows)==sorted(SEEDS["screen"])
            vals=np.array([r["score"] for r in rows])
            assert np.isfinite(vals).all()
            scores.append((-float(vals.mean()),float(vals.std()),rate))
        for i,(neg,sd,rate) in enumerate(sorted(scores),1):
            summary.append(dict(method=method,rate=rate,score=-neg,sd=sd,rank=i))
        chosen[method]=min(scores)[-1]
    return chosen,summary


def main(workers):
    check()
    assert set(FRESH).isdisjoint(sum(SEEDS.values(),[]))
    assert set(k[0] for k in bank()).isdisjoint({k[0] for group in TIMING for k in starts(group)})
    assert read(DATA/"screen"/"choice.json")=={"MC":3,"Baseline":3,"TD":1,"PPO":2}
    BASE.mkdir(parents=True,exist_ok=True)
    write_json(BASE/"plan.json",dict(rates=EXTRA,seeds=FRESH,starts=bank(),
                 document=digest(ROOT/"design"/"MC_EXTENSION.md")))
    extra=[outer(method,s,r,"screen") for s in SEEDS["screen"] for method in MC for r in EXTRA]
    run(workers,extra,starts("screen"))
    screen=extra+[job for job in jobs("screen") if job["method"] in MC]
    verify_trials("mc_extension/screen",screen)
    settings=[dict(seed=j["seed"],method=j["method"],rate=j["rate"],**score(j["path"],256)) for j in screen]
    table("mc_extended_screen",settings)
    chosen,summary=choose(settings)
    write_json(BASE/"choice.json",chosen)
    table("mc_extended_rates",summary)
    print("Rates selected on development data",chosen,flush=True)
    fresh=[outer(m,s,r,"check") for s in FRESH for m,r in chosen.items()]
    run(workers,fresh,bank())
    verify_trials("mc_extension/check",fresh)
    measurements=[]
    for j in fresh:
        path=j["path"]
        seed=j["seed"]
        ref=outer("PPO",seed,.0003,"check")["path"]
        with np.load(path/"sample.npz") as first,np.load(ref/"sample.npz") as same:
            for k in ("r","obs","z","lp","w","v"):
                np.testing.assert_array_equal(first[k],same[k])
        metrics=score(path,512)
        measurements.append(dict(seed=seed,method=j["method"],rate=j["rate"],**metrics,
                                 gap=metrics["score"]-score(ref,512)["score"]))
    table("mc_extended_test",measurements)
    final=table("mc_extended_spread",profile(measurements,["method"],
        ["fixed","changed","score","gap","bounded","inverted_s","torso_head_s"]))
    for r in final:
        if r["metric"]=="score":
            print(r["method"],round(r["mean"],3),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("-j",type=int,default=4)
    main(cli.parse_args().j)

