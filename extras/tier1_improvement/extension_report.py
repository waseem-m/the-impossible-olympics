"""Read and verify the extension evidence without fitting or simulating."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import fmean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from archive_store import workspace
from tier1.common import read, rows, save, sha, write_csv
from tier1_improvement.earth_extensions import INITIAL, LEAP, jobs_for
from tier1_improvement.hurdle_gae_report import publish as publish_b
from tier1_improvement.run import reduce_scores


def earth_input(kind, name, root, prior, age):
    if name.startswith("high-"):
        label = name.replace("high-", "C-warm-")
        evidence = INITIAL/"evaluations"/f"{label}-age-{age:03}.json"
        weights = INITIAL/"motor"/label/f"age-{age:03}"/"policy.pt"
    elif kind=="A" and age<=300:
        evidence = INITIAL/"evaluations"/f"{name}-age-{age:03}.json"
        weights = prior/f"age-{age:03}"/"policy.pt"
    else:
        path = prior if kind=="Leap" and age<=150 else root/name
        evidence = path/f"age-{age:03}"/"evaluation.json"
        weights = evidence.with_name("policy.pt")
    receipt = read(evidence)
    assert sha(weights)==receipt.get("checkpoint",receipt.get("policy"))
    assert sha(weights)==read(weights.with_name("complete.json"))["policy"]
    info = dict(experiment=kind,name=name,age=age,policy=sha(weights),receipt=sha(evidence))
    return receipt["rows"],info


def earth_report(kind, root, out):
    reg = read(root/"registration.json")
    complete = read(root/"complete.json")
    frozen = read(INITIAL/"frozen.json")
    references = read(INITIAL/"registration.json")["references"]
    fingerprints = lambda rs: [(r["key"],r["start"],r["physics"],r["tape"]) for r in rs]
    matched = fingerprints(frozen["Leap"])
    assert all(fingerprints(v)==matched for v in frozen.values())
    assert [row[0] for row in matched] == reg["keys"]
    jobs = {job[1]:job[2] for job in jobs_for(kind,root,reg["code"])}
    curves = rows(root/"learning.csv")
    manifest = []
    evaluated = 0
    frozen_receipt = sha(INITIAL/"frozen.json")
    for summary in curves:
        name = summary["name"]
        age = int(summary["age"])
        if name in frozen and summary["group"]=="frozen":
            race_results = frozen[name]
            ref = references[name]
            actual = sha(workspace()/ref["path"])
            assert actual == ref["checksum"]
            item = dict(experiment=kind,name=name,age=age,policy=actual,receipt=frozen_receipt)
        else:
            race_results,item = earth_input(kind,name,root,jobs.get(name),age)
        assert fingerprints(race_results)==matched
        assert all(float(summary[k]) == v for k,v in reduce_scores(race_results).items())
        if summary["group"] == "extended" and age > (300 if kind=="A" else 150):
            evaluated += sum(r["commands"] for r in race_results)
        manifest.append(item)
    write_csv(out/f"{kind.lower()}-learning.csv",curves)
    areas = []
    for name in sorted({r["name"] for r in curves if r["group"]!="frozen"}):
        sequence = [r for r in curves if r["name"]==name]
        grid = [int(r["decisions"]) for r in sequence]
        assert grid[0]==0 and all(a<b for a,b in zip(grid,grid[1:]))
        areas.append(dict(name=name,seed=sequence[0]["seed"],
            finish_auc=float(np.trapezoid([int(r["finishes"])/int(r["n"]) for r in sequence],grid)/grid[-1]),
            distance_auc=float(np.trapezoid([float(r["metres"]) for r in sequence],grid)/grid[-1]),
            survival_time_auc=float(np.trapezoid([float(r["time"]) for r in sequence],grid)/grid[-1])))
    write_csv(out/f"{kind.lower()}-areas.csv",areas)
    write_csv(out/f"{kind.lower()}-manifest.csv",manifest)
    for name in jobs:
        parity = read(root/name/"resume-validation.json")
        assert parity["exact"] and parity["decisions"]==225_000
    costs = dict(fit_new=complete["new_decisions"],fit_repeated=complete["verification_decisions"],
                 workers=[{**v, "resume_receipt":sha(root/v["name"]/"resume-validation.json")}
                          for v in sorted(complete["details"],key=lambda v:v["name"])],
                 fitting_wall=complete["training_wall_seconds"], elapsed=complete["wall_seconds"],
                 eval_new=evaluated,code=reg["code"],registration=sha(root/"registration.json"),
                 receipt=sha(root/"complete.json"))
    save(out/f"{kind.lower()}-cost.json",costs)
    return curves


def plot_earth(curves, out):
    fig, axes=plt.subplots(2,2,figsize=(10,7),layout="constrained",sharex="col")
    for col,(rows,kind) in enumerate(zip(curves,("A","Leap"),strict=True)):
        parent = next(r for r in rows if r["name"]=="Leap")
        plot_metrics = ("finishes","metres")
        variants = (("A-cell0","γ .990"),("A-cell1","γ .998")) if kind=="A" else (
                   ("high-","σ .30"),("seed-","Native σ"))
        for panel,(ax,metric) in enumerate(zip(axes[:, col],plot_metrics,strict=True)):
            for (prefix,title),color in zip(variants,("#a24d22","#087974"),strict=True):
                subset = [r for r in rows if r["name"].startswith(prefix)]
                runs = [[r for r in subset if r["seed"]==seed] for seed in sorted({r["seed"] for r in subset})]
                x = [int(r["decisions"])/1e6 for r in runs[0]]
                curves_by_seed = [[float(r[metric]) for r in run] for run in runs]
                for y in curves_by_seed:
                    ax.plot(x,y,color=color,alpha=.3)
                ax.plot(x,np.mean(curves_by_seed,axis=0),color=color,lw=2,marker="o",label=title)
            ax.axhline(float(parent[metric]),linestyle="--",color="#424c59",label="Frozen Leap")
            ax.axvline(.9 if kind=="A" else .45,linestyle=":",color="#969fa9")
            ax.set(ylabel="Finishes out of 12" if metric=="finishes" else "Mean metres",
                   xlabel="Environment decisions (millions)" if panel else "")
            if panel==0:
                ax.set_title("A · Earth discount" if kind=="A" else "Leap · warm start")
                ax.set_ylim(-.5,12.5)
                ax.legend(loc="best",fontsize=8)
            ax.spines[["top","right"]].set_visible(False)
            ax.grid(alpha=.2)
    fig.suptitle("20-second Earth running · paired development starts")
    fig.savefig(out,dpi=155)
    plt.close(fig)


def index(row, mode, name):
    return next(r for r in row["branches"] if r["mode"]==mode and r["name"]==name)


def running_summary(source, out):
    selection = read(source/"fixed-recipients.json")
    assessment = read(source/"diagnosis.json")
    summary, per_key = [], []
    for law, alteration in selection.items():
        heats = [r for r in assessment if r["event"]==law]
        exposed = [r for r in heats if r["reached"]]
        assert all(r["prefix_commands"] == r["onset"]*125 for r in exposed)
        for mode in ("earth","changed"):
            paired = {name:[index(r,mode,name) for r in exposed] for name in ("Switch","Flux","Leap")}
            baseline = paired["Switch"]
            fixed = paired[alteration]
            oracle = [max((paired[k][i] for k in paired),key=lambda x:(x["survived"],x["response"]))
                      for i in range(len(exposed))]
            failures = sum(not r["survived"] for r in baseline)
            for method,traces in [("Switch",baseline),("fixed",fixed),("hindsight",oracle),
                                  ("Flux",paired["Flux"]),("Leap",paired["Leap"])]:
                footprint = [r["during"] for r in traces if r["during"]["n"]]
                def average(field):
                    return fmean([r[field] for r in traces]) if traces else None
                summary.append(dict(law=law,mode=mode,method=method,recipient=alteration if method=="fixed" else method,
                    starts=len(heats),exposed=len(exposed),finishes=sum(r["survived"] for r in traces),
                    rescues=sum(not b["survived"] and r["survived"] for b,r in zip(baseline,traces,strict=True)),
                    incumbent_exposed_failures=failures,
                    harms=sum(b["survived"] and not r["survived"] for b,r in zip(baseline,traces,strict=True)),
                    responses_m=average("response"),restoration_m=average("recovery"),
                    mean_finish_m=(sum(r["metres"] for r in traces)
                                    +sum(r["prefix_metres"] for r in heats if not r["reached"]))/len(heats),
                    post_restore=sum(r["restored"] for r in traces),
                    mean_foot_support=float(np.mean([r["foot_contact"] for r in footprint])) if footprint else None,
                    mean_actuator_force=float(np.mean([r["actuator_force"] for r in footprint])) if footprint else None,
                    restored_reference_checks=sum(r["verified"] for r in traces)))
            for heat in exposed:
                for name in paired:
                    branch = index(heat,mode,name)
                    per_key.append(dict(key=heat["key"],law=law,mode=mode,incumbent="Switch",name=name,
                        **{k:branch[k] for k in ("survived","metres","stop","response","recovery","restored","verified")}))
    write_csv(out/"running-diagnostics.csv",summary)
    write_csv(out/"running-diagnostics-paired.csv",per_key)
    return summary


def hurdle_summary(source, out):
    values = read(source/"hurdles.json")
    summaries = []
    for name in dict.fromkeys(r["name"] for r in values):
        for panel in (*dict.fromkeys(r["panel"] for r in values),"all"):
            group = [r for r in values if r["name"]==name and (panel=="all" or r["panel"]==panel)]
            phases = Counter(r["first_failure"]["phase"] for r in group if r["first_failure"])
            discrepancies = Counter(evt["term"] for r in group for evt in r["proxy"] if not evt["judged_jump"])
            outcomes = Counter(r["reason"] for r in group)
            summaries.append(dict(name=name,panel=panel,n=len(group),legal=sum(r["legal"] for r in group),
                mean_prefix=fmean(r["prefix"] for r in group), hit=sum(r["hit"] for r in group),
                falls=sum(r["fall"] for r in group),mean_metres=fmean(r["metres"] for r in group),
                positive_clean_without_jump=discrepancies["clean"],
                delayed_credit_without_jump=discrepancies["beyond"],
                revoked_credit_without_jump=discrepancies["clean_revoked"],
                phases="; ".join(f"{p}={c}" for p,c in sorted(phases.items())),
                outcomes="; ".join(f"{p}={c}" for p,c in sorted(outcomes.items()))))
    write_csv(out/"hurdle-diagnostics.csv",summaries)
    details = []
    for trial in values:
        for bar in trial["bars"]:
            details.append(dict(name=trial["name"],key=trial["key"],panel=trial["panel"],
                                judge_status=trial["reason"],**bar))
    write_csv(out/"hurdle-diagnostics-bars.csv",details)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("destination",type=Path)
    ap.add_argument("--source",type=Path,default=workspace()/"athlete-budget-extensions/extras/results/artifacts")
    ap.add_argument("--part",choices=("B","Earth","diagnostics","all"),default="all")
    opt = ap.parse_args()
    out, raw = opt.destination,opt.source
    out.mkdir(exist_ok=True)
    if opt.part in ("Earth","all"):
        data = [earth_report(k,raw/f"earth-extension-{k.lower()}-v1",out) for k in ("A","Leap")]
        plot_earth(data,out/"earth-learning.png")
    if opt.part in ("diagnostics","all"):
        source = raw/"frozen-athlete-diagnostics-v1"
        running_summary(source,out)
        hurdle_summary(source,out)
        data = read(source/"complete.json")
        data["receipts"] = {p.name:sha(p) for p in sorted(source.glob("*.json"))}
        data["code"] = read(source/"registration.json")["code"]
        save(out/"diagnostics-cost.json",data)
    if opt.part in ("B","all"):
        source = raw/"full-biped-gae-v1"
        publish_b(source,out/"biped-gae")
        timing=read(source/"training-time.json")
        confirmation=[sha(p) for p in sorted((source/"fits").glob("*/parity-384.json"))]
        assert len(confirmation)==6
        save(out/"biped-gae"/"timing-parity.json",dict(**timing,parity_384_receipts=confirmation,
                   repeated_commands=6*384*4096,new_commands=6*(1536-384)*4096,
                   scoring_finished=read(source/"scoring.json")["finished"],
                   code=read(source/"registration.json")["code"]))


if __name__=="__main__":
    main()
