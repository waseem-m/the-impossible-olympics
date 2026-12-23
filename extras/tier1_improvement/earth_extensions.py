"""Validated window-boundary continuation of the existing Earth Biped careers."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import subprocess
import time

import torch

from archive_store import artifacts, workspace
from tier1.common import of_state, read, save, sha, stamp, versions, write_csv
from tier1.train import restore, snapshot
from tier1_improvement.evaluate import score_job
from tier1_improvement.fit import REG, model_for
from tier1_improvement.run import reduce_scores

INITIAL = workspace()/"tier1-initial-tranche/extras/results/artifacts/tier1-improvement-initial-v1"
LEAP = workspace()/"leap-exploration/extras/results/artifacts/leap-exploration-v1"


def equal(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a,b)
    if isinstance(a, dict):
        return isinstance(b,dict) and a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):
        return isinstance(b,(tuple,list)) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b


def archive_state(folder, age):
    path = folder/f"age-{age:03}"/"resume.pt"
    expected = read(path.parent/"complete.json")["resume"]
    assert sha(path)==expected
    return torch.load(path,weights_only=True),expected


def fit(job):
    kind, name, original, out, rev = job
    start, boundary, end = (225,300,1000) if kind=="A" else (75,150,300)
    ages = [boundary,500,750,1000] if kind=="A" else [boundary,225,300]
    before,first_hash=archive_state(original,start)
    wanted,boundary_hash=archive_state(original,boundary)
    spec=read(original/"origin.json")
    assert equal(before["origin"],wanted["origin"]) and equal(spec,before["origin"])
    assert versions()==spec["versions"]
    folder=out/name
    folder.mkdir()
    model=model_for(spec["seed"],spec["gamma"],spec["lambda"],spec["method"],spec["parent"],start)
    model.body,model.arm="biped","T1"
    model.path,model.origin,model.logs=folder,spec,[]
    model.checkpoint_ages=ages
    restore(model,before)
    wall=time.monotonic()
    model.started=wall
    model.before=model.audit["elapsed_s"]
    # Fit only the validation segment first. For both arms LR and clip are constant.
    try:
        model.learn((boundary-start)*3000,log_interval=None,reset_num_timesteps=False)
        at_boundary=snapshot(model,boundary)
        for k in ("policy","optimizer","updates","step","torch_rng","numpy_rng","origin"):
            assert equal(at_boundary[k],wanted[k]),(name,k)
        for k in ("poses","first","worlds","used","unbroken","falls","slots"):
            assert at_boundary["totals"][k]==wanted["totals"][k],(name,k)
        save(folder/"resume-validation.json",dict(initial=first_hash,target=boundary_hash,
                                                   decisions=(boundary-start)*3000,
                                                   wall_seconds=time.monotonic()-wall,
                                                   tensors=of_state(at_boundary["policy"]),exact=True))
        print(stamp(),kind,name,"resume exact at",boundary*3000,flush=True)
        train_start=time.monotonic()
        reference_optimizer_s=model.audit["optimizer_s"]
        model.learn((end-boundary)*3000,log_interval=None,reset_num_timesteps=False)
        assert model.num_timesteps==end*3000 and model._n_updates==end*10
        done=dict(name=name,seed=spec["seed"],gamma=spec["gamma"],gae_lambda=spec["lambda"],
                  final_decisions=end*3000,new_decisions=(end-boundary)*3000,verification_decisions=(boundary-start)*3000,
                  fitting_worker_seconds=time.monotonic()-train_start,worker_seconds=time.monotonic()-wall,
                  optimizer_seconds=model.audit["optimizer_s"]-reference_optimizer_s,code=rev)
        save(folder/"done.json",done)
        return done
    finally:
        model.env.close()


def jobs_for(kind,out,rev):
    if kind=="A":
        return [(kind,name,INITIAL/"motor"/name,out,rev)
                for i in (0,1) for seed in REG["A_seeds"] for name in [f"A-cell{i}-{seed}"]]
    return [(kind,f"seed-{seed}",LEAP/f"seed-{seed}",out,rev) for seed in REG["C_seeds"]]


def run(kind,workers):
    start=time.monotonic()
    out=artifacts(f"earth-extension-{kind.lower()}-v1",expected=1<<29)
    out.mkdir()
    rev=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    jobs=jobs_for(kind,out,rev)
    keys=REG["earth_keys"]
    save(out/"registration.json",dict(code=rev,kind=kind,keys=keys,started=stamp(),
                                      jobs=[j[1] for j in jobs],fixed_settings="original paired pilots"))
    with ProcessPoolExecutor(workers) as pool:
        futures=[pool.submit(fit,j) for j in jobs]
        details=[f.result() for f in as_completed(futures)]
    training_wall=time.monotonic()-start
    results=[]
    for _,name,origin,_,_ in jobs:
        seed=int(name.split("-")[-1])
        record=read(origin/"origin.json")["parent"] or dict(schema="tier1")
        prior_locations=(INITIAL/"evaluations" if kind=="A" else origin)
        for age in ([0,75,150,225,300,500,750,1000] if kind=="A" else [0,75,150,225,300]):
            if kind=="A" and age<=300:
                prior=read(prior_locations/f"{name}-age-{age:03}.json")
                rr=prior["rows"]
            elif kind=="Leap" and age<=150:
                rr=read(prior_locations/f"age-{age:03}"/"evaluation.json")["rows"]
            else:
                folder=out/name/f"age-{age:03}"
                checkpoint=folder/"policy.pt"
                digest=sha(checkpoint)
                assert digest==read(folder/"complete.json")["policy"]
                _,rr=score_job((name,checkpoint,record,keys))
                save(folder/"evaluation.json",dict(checkpoint=digest,rows=rr))
            results.append(dict(name=name,group="extended",seed=seed,age=age,decisions=age*3000,**reduce_scores(rr)))
            if kind=="Leap":
                control=read(INITIAL/"evaluations"/f"C-warm-{seed}-age-{age:03}.json")["rows"]
                assert [(r["start"],r["physics"],r["tape"]) for r in rr] == [(r["start"],r["physics"],r["tape"]) for r in control]
                results.append(dict(name=f"high-{seed}",group="high",seed=seed,age=age,decisions=age*3000,**reduce_scores(control)))
    for n,rr in sorted(read(INITIAL/"frozen.json").items()):
        results.append(dict(name=n,group="frozen",seed=0,age=0,decisions=0,**reduce_scores(rr)))
    write_csv(out/"learning.csv",results)
    save(out/"complete.json",dict(kind=kind,details=details,new_decisions=sum(x["new_decisions"] for x in details),
                                  verification_decisions=sum(x["verification_decisions"] for x in details),
                                  training_wall_seconds=training_wall,
                                  wall_seconds=time.monotonic()-start,finished=stamp()))
    print(stamp(),kind,"extension finished",flush=True)


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("kind",choices=("A","Leap"))
    ap.add_argument("--workers",type=int,default=2)
    a=ap.parse_args()
    run(a.kind,a.workers)
