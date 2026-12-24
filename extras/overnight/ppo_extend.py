"""Extend the most informative paired optimizer contrast from three to nine million."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from math import sqrt
from statistics import fmean
import subprocess
from time import monotonic

from archive_store import artifacts
from refinement.earth import FullLearner, TimeLimit
from tier1.common import read, save, sha, stamp, versions
from tier1.train import restore, snapshot
from tier1_improvement.earth_extensions import archive_state, equal
from tier1_improvement.fit import model_for

SEEDS=(190451,190452)
REPLAY_FROM=750
BRANCH=1000
AGES=(BRANCH,1500,2000,2500,3000)


def choose(ev):
    with (ev/"summary.csv").open(newline="") as f:
        rows={(r["name"],int(r["age"])):r for r in csv.DictReader(f) if r["split"]=="development"}
    contrasts=[]
    def name(rate, normalize,seed):
        return f"rate-{rate}-{normalize}-{seed}"
    for factor,control,treatment in (
        ("normalization-high",(.0001,0),(.0001,1)),
        ("normalization-low",(.00003,0),(.00003,1)),
        ("rate-raw",(.0001,0),(.00003,0)),
        ("rate-normalized",(.0001,1),(.00003,1)),
    ):
        paired=[]
        for s in SEEDS:
            c=name(*control,s)
            t=name(*treatment,s)
            ages=(400,500,750,1000)
            if not all((n,a) in rows for n in (c,t) for a in ages):
                continue
            # Emphasize two-seed relevance and the recent learning trajectory at
            # 1.2M–3M. A race finish counts more than an early metres gain.
            def utility(check,age):
                r=rows[(check,age)]
                return 10*int(r["finishes"])/int(r["n"])+float(r["distance"])
            series=[utility(t,a)-utility(c,a) for a in ages]
            growth=[utility(x,1000)-utility(x,400) for x in (c,t)]
            paired.append(dict(control=c,treatment=t,seed=s,delta=series,within_growth=growth))
        if len(paired)==len(SEEDS):
            strong=fmean(fmean(abs(d) for d in p["delta"][-2:]) for p in paired)
            agreement=abs(fmean(p["delta"][-1] for p in paired))
            growth=fmean(sqrt(max(0.,max(p["within_growth"]))) for p in paired)
            contrasts.append(dict(factor=factor,pairs=paired,leverage=strong+.5*agreement+growth))
    best=max(contrasts,key=lambda d:d["leverage"])
    return best,contrasts


def fit(job):
    name,source,out,cutoff=job
    path=out/name
    path.mkdir()
    begin=monotonic()
    before,base_hash=archive_state(source/name,REPLAY_FROM)
    expected,stop_hash=archive_state(source/name,BRANCH)
    spec=before["origin"]
    assert spec==expected["origin"] and spec["versions"]==versions()
    m=model_for(spec["seed"],.998,.95,"fresh",None,REPLAY_FROM,learner=FullLearner,
                settings_override=spec["settings"])
    save(path/"origin.json",spec)
    m.body,m.arm,m.path,m.origin,m.logs="biped","T1",path,spec,[]
    m.checkpoint_ages,m.cutoff=AGES,float("inf")
    optimizer_start=before["totals"]["optimizer_s"]
    restore(m,before)
    m.before,m.started=m.audit["elapsed_s"],monotonic()
    lr=spec["rate"]
    m.lr_schedule=lambda _:lr
    try:
        m.learn((BRANCH-REPLAY_FROM)*3000,reset_num_timesteps=False,log_interval=None)
        current=snapshot(m,BRANCH)
        for key in ("policy","optimizer","updates","step","torch_rng","numpy_rng","origin"):
            assert equal(current[key],expected[key]),(name,key)
        for key in ("poses","worlds","first","used","falls","slots","switches","unbroken"):
            assert current["totals"][key]==expected["totals"][key],(name,key)
        checked=monotonic()-begin
        replay=(BRANCH-REPLAY_FROM)*3000
        save(path/"resume-validation.json",dict(from_age=REPLAY_FROM,to_age=BRANCH,source=base_hash,target=stop_hash,
                                               verified=True,seconds=checked,commands=replay))
        print(stamp(),name,"exact 3M replay",checked,flush=True)
        m.lr_schedule=lambda _:lr*(.1+.9*max(0.,(AGES[-1]-m.num_timesteps/3000)/(AGES[-1]-BRANCH)))
        m.cutoff=cutoff
        try:
            m.learn((AGES[-1]-BRANCH)*3000,reset_num_timesteps=False,log_interval=None)
        except TimeLimit:
            pass
        age=m.num_timesteps//3000
        result=dict(name=name,age=age,complete=age==AGES[-1],new_commands=(age-BRANCH)*3000,
                    verification_commands=replay,verification_seconds=checked,seconds=monotonic()-begin,
                    optimizer_seconds=m.audit["optimizer_s"]-optimizer_start)
        save(path/"done.json",result)
        print(stamp(),name,result,flush=True)
        return result
    finally:
        m.env.close()


def main(workers,cutoff):
    source=artifacts("overnight-rate")
    ev=artifacts("overnight-eval-rate")
    out=artifacts("overnight-rate-long",expected=768<<20)
    out.mkdir()
    begin=monotonic()
    selected,candidates=choose(ev)
    names=[p[key] for p in selected["pairs"] for key in ("control","treatment")]
    save(out/"registration.json",dict(jobs=names,ages=AGES,selected=selected,candidates=candidates,
          selection_inputs=sha(ev/"development.json"),training_ancestor=sha(source/"registration.json"),
          provenance="The fixed endpoint answers this selected contrast only. The best of several early contrasts is exploratory.",
          schedule="Preserve original arm-specific constant LR through 3M, linear decay to 0.1x terminal at 9M",
          started=stamp(),code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()))
    with ProcessPoolExecutor(workers) as pool:
        fixes=list(pool.map(fit,[(n,source,out,cutoff) for n in names]))
    save(out/"complete.json",dict(seconds=monotonic()-begin,finished=stamp(),results=fixes))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--cutoff",type=float,required=True)
    a=p.parse_args()
    main(a.workers,a.cutoff)
