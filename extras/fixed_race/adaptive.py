"""Select, execute and score matched follow-ups without opening prior test results."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from shutil import disk_usage
from statistics import median
import subprocess
import time

import numpy as np
import torch

from archive_store import GIB
from hpo import design
from hpo.preflight import equal
from refinement.evaluation import records
from tier1.common import read, save, sha, stamp
from . import interventions
from .report import metric
from .study import CLOSE, batch, cases, format_job, safe_resources

TRAIN_STOP=CLOSE-2*3600
RIVAL_ROOT=Path("/mnt/shared/Project_in_RL/olympic-tier1/extras/results/artifacts/tier1-v1/living/biped")
SEEDS=(208041,208042,208043)
WINDOWS={"wide":(1_572_864,3_145_728,6_291_456),"switch":(900_000,1_800_000,3_600_000)}
HURDLE="horizon/wide/1536"
RUNNER="Switch"
CATALOGUE={
    "warm-hpo": ("switch",("lower-rate",)),
    "domain-randomization": ("switch",("random-physics",)),
    "competence-curriculum": ("wide",("curriculum",)),
    "terminal-pace": ("wide",("pace",)),
    "prior-policy-kl": ("wide",("self-distill",)),
    "learned-layout-rival": ("wide",("rival",)),
}


def readiness(root):
    early=read(root/"early-validation.json")["results"]
    calibration=read(root/"calibration.json")
    registration=read(root/"registration.json")["historical"]
    def anchor(group,name):
        rows=early.get(group,{}).get("ranked",[])
        actor=next((r for r in rows if r["name"]==name),None)
        if actor is None:
            return None
        c=calibration[group]
        counts=c["counts"][str(c["line"])]
        match=next((v for k,v in counts.items() if registration[k]["name"]==name),None)
        return dict(actor=actor,counts=match,competitors=rows)
    return anchor("biped-running",RUNNER),anchor("biped-hurdles",HURDLE)


def rival_specs():
    out=[]
    source=RIVAL_ROOT/"bank/fit.json"
    if not source.is_file():
        return []
    # Read the plan index only. No visits to the historical test bank.
    menu=read(source)["choice"]["index"]
    for i in (74111,74112,74113):
        p=RIVAL_ROOT/f"rival-{i}"
        if not (p/"done.json").is_file() or not (p/"policy.pt").is_file():
            return []
        rec=read(p/"done.json")
        if rec["mode"]!="layout" or rec["weights"]!=sha(p/"policy.pt"):
            return []
        out.append(dict(rival=str(p),rival_sha=rec["weights"],menu=menu))
    return out


def deficits(root,evidence=None):
    run,hurdle=readiness(evidence or root)
    gap={}
    if run and run["counts"]:
        counts=run["counts"]
        if run["actor"]["score"][0]>=.75:
            drop=max(0,(counts["ordinary"]-counts["hard"])/24)
            if drop>=.10:
                gap["domain-randomization"]=(drop,"Switch retains ordinary completion but loses finishes on the hard calibration panel.")
            if run["actor"]["score"][0] < .97 and drop>=.05:
                gap["warm-hpo"]=(.65*drop,"Switch retains its native gait; a conservative rate comparison is feasible.")
    if hurdle and hurdle["counts"]:
        counts=hurdle["counts"]
        loss=max(0,(counts["ordinary"]-counts["hard"])/24)
        if hurdle["actor"]["score"][0]>=.80 and loss>=.10:
            gap["competence-curriculum"]=(loss,"Wide is competent on ordinary courses and loses finishes on harder geometry.")
            if rival_specs():
                gap["learned-layout-rival"]=(.9*loss,"Wide has a hard-layout deficit and frozen learned layout selectors are available.")
        leader=hurdle["actor"]["score"]
        pace=[r["score"][1]/leader[1]-1 for r in hurdle["competitors"] if leader[1]
              and r["score"][0]>=leader[0]-.10]
        if pace and max(pace)>=.025:
            gap["terminal-pace"]=(max(pace),"Comparable legal finishers show a pace opportunity for the strongest reliable anchor.")
        prior=root/"geometry-pilot"/"summary-1572864.json"
        if prior.exists():
            arms=read(prior)["arms"]
            # This receipt uses validation scenarios, never the pilot's later test panel.
            missing=[arms["frozen-parent"]["rate"]-arms[f"{seed}-randomized"]["rate"]
                     for seed in (207731,207732,207733)]
            if sum(x>=.04 for x in missing)>=2 and loss>=.08:
                gap["prior-policy-kl"]=(median(missing),"Randomized continuation lost competence relative to its own earlier parent.")
    return gap


def record_jobs(root,kind,parents,rivals):
    family,options=CATALOGUE[kind]
    shared=dict(family=family,method="whole" if family=="wide" else "uniform",
                parent=parents[HURDLE if family=="wide" else RUNNER])
    jobs=[]
    for index,seed in enumerate(SEEDS):
        for label,flags in (("control",()),("treatment",options)):
            cfg=design.recipe(family,lr_mult=.55 if "lower-rate" in flags else 1.)
            job=dict(shared,seed=seed,cfg=cfg,options=list(flags))
            if kind=="prior-policy-kl":
                job.update(teacher=parents[HURDLE],randomized=True)
            if kind=="competence-curriculum":
                job.update(randomized=True)
            if kind=="learned-layout-rival":
                job.update(rivals[index])
            jobs.append((f"{seed}-{label}",job))
    return dict(id=kind,family=family,ages=WINDOWS[family][:2],jobs=jobs)


def cost(root,spec):
    """Worker-hours from actual fixed-race training progress when available."""
    observed=[]
    family=spec["family"]
    if family=="wide":
        samples=list((root/"geometry-pilot/runs").glob("*/progress.json"))
    else:
        samples=[]
    samples+=list((root/"followups").glob("*/runs/*/progress.json"))
    for path in samples:
        job=path.with_name("job.json")
        if job.is_file() and read(job)["family"]==family:
            r=read(path)
            if r["seconds"]>=30 and r["increment"]>0:
                observed.append(r["increment"]/r["seconds"])
    # Initial conservative estimate is replaced by measured receipts.
    rate=median(observed) if observed else 1100.
    end=spec["ages"][-1]
    inherited=spec.get("inherited",0)
    return len(spec["jobs"])*(max(0,end-inherited)/rate+300)/3600


def resource_fit(root,spec,workers,now):
    reserve=512*2**20
    for path in (root/"geometry-pilot/runs").glob("*/progress.json"):
        reserve=max(reserve,read(path)["packet_bytes"]*len(spec["jobs"])*6)
    return (safe_resources(root) and disk_usage(root).free>=50*GIB+reserve and
            now+3600*(1.35*cost(root,spec)/min(workers,len(spec["jobs"]))+.5)<TRAIN_STOP)


def validation_response(summary):
    return median(row["finish_change"] for row in summary["paired_seeds"])


def choose(root,registry,workers,now,evidence_root=None):
    specs=registry["candidates"]
    ready=deficits(root,evidence_root)
    evidence={}
    for key in specs:
        spec=specs[key]
        receipt=root/"followups"/key/f'dev-{spec["ages"][-1]}.json'
        decision=receipt.parent/"decision.json"
        matches=(evidence_root is None or
                 (decision.is_file() and read(decision).get("spec",{}).get("benchmark")==str(evidence_root)))
        if receipt.is_file() and matches:
            evidence[key]=read(receipt)
    prepared=[]
    for key,(value,reason) in ready.items():
        prepared.append((key,value,reason,specs[key]))
    promising=[]
    for key,last in evidence.items():
        spec=specs[key]
        age=spec["ages"][-1]
        prior_path=root/"followups"/key/f'dev-{spec["ages"][0]}.json'
        gain=validation_response(last)
        speed_gain=median(r["pace_change"] or 0. for r in last["paired_seeds"])
        improvements=sum(r["finish_change"]>.015 or
                         (r["finish_change"]>=-.03 and (r["pace_change"] or 0.)>.06)
                         for r in last["paired_seeds"])
        promising_result=(gain>=.025 or (gain>=-.025 and speed_gain>=.07)) and improvements>=2
        if key in specs and promising_result:
            promising.append((key,max(gain,speed_gain/4)))
        if prior_path.is_file():
            prior=read(prior_path)
            reversed_gain=gain>validation_response(prior)+.05 and gain>=-.01
            if promising_result or reversed_gain:
                ext=dict(spec,id=f"{key}-extend",ages=[WINDOWS[spec["family"]][-1]],
                         inherited=age,origin=key,
                         panel_slot=spec["panel_slot"]+100)
                prepared.append((ext["id"],max(.06,gain+.07,speed_gain/4),
                                 "Matched validation endpoints support extension or show a credible reversal.",ext))
    # Keep combinations conditional on two measured compatible effects. A four-arm
    # block preserves the main effects rather than retesting only the combined arm.
    usable=sorted((k,v) for k,v in promising if k in ("competence-curriculum","terminal-pace"))
    if len(usable)==2:
        a,b=(k for k,v in usable)
        control=specs[a]
        jobs=[]
        for name,job in control["jobs"]:
            if not name.endswith("-control"):
                continue
            for label,opts in (("control",()),("treatment",("curriculum","pace")),
                               ("curriculum",("curriculum",)),("pace",("pace",))):
                jobs.append((name.replace("control",label),dict(job,options=list(opts),randomized=True)))
        combo=dict(control,id="curriculum-pace-combination",jobs=jobs,panel_slot=120)
        prepared.append((combo["id"],sum(v for _,v in usable),
                         "Both compatible single-factor comparisons passed on validation.",combo))
    candidates=[]
    for key,value,reason,spec in prepared:
        path=root/"followups"/key
        if not (path/"decision.json").exists() and resource_fit(root,spec,workers,now):
            if evidence_root is not None:
                spec=dict(spec,benchmark=str(evidence_root),benchmark_sha=sha(evidence_root/"registration.json"))
            candidates.append((value/max(.1,cost(root,spec)),key,reason,spec))
    return max(candidates,default=None,key=lambda entry:(entry[0],entry[1]))


def verify(out,spec):
    for label,job in spec["jobs"]:
        if not label.startswith(str(SEEDS[0])):
            continue
        work=out/"preflight"/label
        passed=work/"exact.json"
        if passed.exists():
            continue
        stride=job["cfg"]["steps"]*job["cfg"]["lanes"]
        for mode in ("split","continuous"):
            save(work/mode/"job.json",job,replace=True)
        for n in (stride,2*stride):
            interventions.fit(work/"split",n,1e20,work/"pause")
        interventions.fit(work/"continuous",2*stride,1e20,work/"pause")
        a,b=[torch.load(work/mode/f"state-{2*stride}.pt",weights_only=False) for mode in ("split","continuous")]
        for k in ("policy","optimizer","torch","random","age","updates"):
            assert equal(a[k],b[k]),(label,k)
        for k in ("physics","obs","starts"):
            np.testing.assert_array_equal(a[k],b[k])
        np.testing.assert_array_equal(a["numpy"][1],b["numpy"][1])
        assert a["numpy"][0]==b["numpy"][0] and a["numpy"][2:]==b["numpy"][2:]
        save(passed,dict(verified=stamp(),rollouts=2,label=label))


def copy_recovery(root,out,spec,label,path):
    if not spec.get("origin"):
        return
    source=root/"followups"/spec["origin"]/"runs"/label
    age=spec["inherited"]
    for suffix in (".pt",".json"):
        old=source/f"state-{age}{suffix}"
        new=path/old.name
        if not new.exists():
            import shutil
            shutil.copy2(old,new)
        assert sha(old)==sha(new)


def paired_summary(root,out,spec,age,split,pool,workers):
    from .report import paired
    family=spec["family"]
    group=("biped","running" if family=="switch" else "hurdles")
    benchmark=Path(spec["benchmark"]) if spec.get("benchmark") else root
    if spec.get("benchmark_sha"):
        assert sha(benchmark/"registration.json")==spec["benchmark_sha"]
    card=read(benchmark/"calibration.json")["-".join(group)]
    slot=spec["panel_slot"]
    seeds=((2080500000+slot*1000) if split=="dev" else (2090500000+slot*1000))
    ordinary=48 if split=="dev" else 96
    scenarios=[dict(key=seeds+k,tier=("ordinary" if k<ordinary else "hard"))
               for k in range(72 if split=="dev" else 144)]
    profiles=[]
    for label,job in spec["jobs"]:
        p=out/"runs"/label/f"policy-{age}.pt"
        contract=read(p.with_suffix(".json"))
        profiles.append((label,dict(job["parent"],weights=str(p),checksum=contract["sha"],
                                     activation=job["cfg"]["activation"],residual=family=="switch",
                                     parent=job["parent"] if family=="switch" else None)))
    parent=spec["jobs"][0][1]["parent"]
    profiles.append(("frozen-parent",parent))
    tag=f"{split}-scores-{age}"
    seal=out/f"seal-{tag}.json"
    if not seal.exists():
        save(seal,dict(at=stamp(),profiles={i:r["checksum"] for i,r in profiles},scenarios=scenarios))
    jobs=[format_job(out,tag,group,label,rec,scenarios,card["line"],card["cap"],card["easy"])
          for label,rec in profiles]
    batch(out,pool,jobs,workers,CLOSE-60)
    if not all(job[0].exists() for job in jobs):
        return False
    results={label:read(job[0])["rows"] for (label,_),job in zip(profiles,jobs)}
    paired_seeds=[dict(seed=seed,**paired(results[f"{seed}-treatment"],results[f"{seed}-control"]))
                  for seed in SEEDS]
    extras={}
    if any(label.endswith("-pace") for label in results):
        extras={name:[paired(results[f"{seed}-{name}"],results[f"{seed}-control"]) for seed in SEEDS]
                for name in ("pace","curriculum")}
    save(out/f"{split}-{age}.json",dict(at=stamp(),paired_seeds=paired_seeds,components=extras,
                                      arms={label:metric(rows) for label,rows in results.items()}),replace=True)
    return True


def train(root,out,spec,workers):
    verify(out,spec)
    pause=out/"pause"
    with ProcessPoolExecutor(workers,mp_context=get_context("spawn")) as pool:
        for age in spec["ages"]:
            while time.time()<TRAIN_STOP:
                if not safe_resources(root):
                    time.sleep(60)
                    continue
                if pause.exists():
                    pause.unlink()
                active=[]
                for label,job in spec["jobs"]:
                    path=out/"runs"/label
                    origin=path/"job.json"
                    if not origin.exists():
                        save(origin,job)
                    copy_recovery(root,out,spec,label,path)
                    if not (path/f"policy-{age}.json").exists():
                        active.append(pool.submit(interventions.fit,path,age,TRAIN_STOP,pause))
                while any(not f.done() for f in active):
                    if not safe_resources(root):
                        pause.touch()
                    time.sleep(10)
                for f in active:
                    f.result()
                if all((out/"runs"/label/f"policy-{age}.json").exists() for label,_ in spec["jobs"]):
                    break
            if not all((out/"runs"/label/f"policy-{age}.json").exists() for label,_ in spec["jobs"]):
                return False
            if not (out/f"dev-{age}.json").exists() and not paired_summary(root,out,spec,age,"dev",pool,workers):
                return False
        # These held-back scores are reporting outputs. Only dev receipts affect the queue.
        return paired_summary(root,out,spec,spec["ages"][-1],"independent",pool,workers)


def main(root,workers,dry=False,benchmark=None):
    follow=root/"followups"
    protocol=follow/"registration.json"
    parents=records((HURDLE,RUNNER))
    if protocol.exists():
        registry=read(protocol)
    else:
        rivals=rival_specs()
        specs={key:dict(record_jobs(root,key,parents,rivals),panel_slot=i) for i,key in enumerate(CATALOGUE,1)
               if key!="learned-layout-rival" or rivals}
        registry=dict(at=stamp(),revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                      cutoff=TRAIN_STOP,workers=workers,seeds=SEEDS,candidates=specs,
                      fixed_benchmark_sha=sha(root/"registration.json"))
        if not dry:
            save(protocol,registry)
    while time.time()<TRAIN_STOP:
        outstanding=[p for p in follow.glob("*/decision.json") if not (p.parent/"done.json").is_file()]
        if outstanding:
            path=sorted(outstanding)[0]
            spec=read(path)["spec"]
            out=path.parent
        else:
            chosen=choose(root,registry,workers,time.time(),benchmark)
            if dry:
                print(dict(eligible=sorted(deficits(root,benchmark)),first=chosen and chosen[1]),flush=True)
                return
            if not chosen:
                save(follow/"status.json",dict(at=stamp(),state="no eligible unstarted block",
                     eligible_evidence=sorted(deficits(root,benchmark))),replace=True)
                return
            rank,label,reason,spec=chosen
            out=follow/label
            save(out/"decision.json",dict(at=stamp(),priority=rank,reason=reason,spec=spec))
        try:
            if not train(root,out,spec,workers):
                save(out/"done.json",dict(at=stamp(),state="partial"))
                return
            save(out/"done.json",dict(at=stamp(),state="complete"))
        except Exception:
            import traceback
            error=traceback.format_exc()
            errors=list(out.glob("failure-*.json"))
            save(out/f"failure-{len(errors)}.json",dict(at=stamp(),error=error))
            if not errors:
                time.sleep(30)
                continue
            save(out/"done.json",dict(at=stamp(),state="failed",error=error.splitlines()[-1]))
        print(f'{stamp()} {spec["id"]} {read(out/"done.json")["state"]}',flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    p.add_argument("--workers",type=int,default=12)
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--benchmark",type=Path)
    a=p.parse_args()
    main(a.archive,a.workers,a.dry_run,a.benchmark)
