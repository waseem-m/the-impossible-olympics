"""Build the paired Biped hurdle report from verified frozen scoring receipts."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import fmean, median

from matplotlib.ticker import MaxNLocator
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tier1.common import read, save, sha, write_csv
from tier1_improvement.hurdle_gae import DESIGN, root

ARMS = ("wide", "wideShort")
PANELS = DESIGN["panels"]
SEEDS = DESIGN["training_seeds"]
REASONS = ("legal", "contact", "landing_fall", "other_fall", "timeout", "missed_clearance")


def score_metrics(records):
    counts = Counter(r["failure"] for r in records)
    assert set(counts) <= set(REASONS)
    return dict(n=len(records), **{k:counts[k] for k in REASONS},
                finish_rate=counts["legal"]/len(records), mean_prefix=fmean(r["prefix"] for r in records),
                mean_metres=fmean(r["metres"] for r in records),
                median_finish_s=median([r["time"] for r in records if r["legal"]]) if counts["legal"] else None)


def courses(records,panel):
    return records if panel == "all" else [r for r in records if r["panel"]==panel]


def race_outcomes(left,right):
    tallies = Counter()
    times = []
    for a,b in zip(left,right,strict=True):
        assert (a["key"],a["panel"],a["start"],a["physics"]) == (b["key"],b["panel"],b["start"],b["physics"])
        if a["legal"] and b["legal"]:
            times.append(a["time"]-b["time"])
            if a["stop"] == b["stop"]:
                outcome = "tie"
            else:
                outcome = "wide_win" if a["stop"] < b["stop"] else "short_win"
        elif a["legal"] or b["legal"]:
            outcome = "wide_win" if a["legal"] else "short_win"
        else:
            outcome = "no_winner"
        tallies[outcome] += 1
    return dict(n=len(left), legal_wide=sum(r["legal"] for r in left),
                legal_short=sum(r["legal"] for r in right),
                delta_pp=100*(sum(r["legal"] for r in left)-sum(r["legal"] for r in right))/len(left),
                **{k:tallies[k] for k in ("wide_win","short_win","tie","no_winner")},
                joint_finishers=len(times), mean_time_delta=fmean(times) if times else None,
                median_time_delta=median(times) if times else None)


def plot(curve,pairs,path,ages):
    fig,axes=plt.subplots(1,2,figsize=(11,4.35),layout="constrained")
    colors={"wide":"#087974","wideShort":"#a24d22"}
    labels={"wide":"Wide · λ .995","wideShort":"WideShort · λ .950"}
    for arm in ARMS:
        series=[]
        for seed in SEEDS:
            data=[r for r in curve if (r["arm"],r["seed"],r["panel"])==(arm,seed,"all")]
            assert [r["age"] for r in data] == ages
            values=[100*r["finish_rate"] for r in data]
            series.append(values)
            axes[0].plot(ages,values,color=colors[arm],alpha=.25)
        axes[0].plot(ages,np.mean(series,axis=0),color=colors[arm],lw=2.2,marker="o",label=labels[arm])
    axes[0].set(title="Legal finishes over training",xlabel="PPO updates",
                ylabel="Legal finishes (%)",ylim=(-2,102))
    if len(ages) <= 6:
        axes[0].set_xticks(ages)
    else:
        axes[0].xaxis.set_major_locator(MaxNLocator(integer=True,nbins=7))
        axes[0].axvline(384,color="#737b86",linestyle=":",label="Original reporting gate")
    axes[0].legend(loc="best", fontsize=8)
    panels=("all",*PANELS)
    for i, seed in enumerate((*SEEDS,"all")):
        by_panel = {r["panel"]:r["delta_pp"] for r in pairs if r["seed"]==seed}
        axes[1].plot(panels,[by_panel[p] for p in panels],marker="D" if seed == "all" else "o",
                     lw=2.4 if seed == "all" else 1.2,color="#20252c" if seed == "all" else None,
                     alpha=1 if seed == "all" else .55,label="Paired mean" if seed == "all" else str(seed))
    axes[1].axhline(0,color="#9098a0",lw=1)
    axes[1].set(title="Final checkpoint across panels", ylabel="Wide − WideShort (percentage points)")
    axes[1].legend(loc="best",fontsize=8)
    for ax in axes:
        ax.grid(axis="y",alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("Biped hurdle GAE replication · three paired continuations",fontsize=13)
    fig.savefig(path,dpi=175)
    plt.close(fig)


def publish(source,destination):
    registration=read(source/"registration.json")
    ages=registration["ages"]
    end=ages[-1]
    fits=read(source/"fits.json")
    scoring=read(source/"scoring.json")
    out=destination
    out.mkdir()
    by_run = {}
    proof = []
    for fit in fits:
        seed,arm = fit["seed"],fit["arm"]
        path = source/"fits"/fit["job"]
        assert sha(path/"config.json")==fit["config"] and sha(path/"progress.csv")==fit["progress"]
        assert len({fit["checkpoints"][str(age)] for age in ages})==len(ages)
        for age in ages:
            filename = f'{fit["job"]}-a{age:03}'
            p = source/"evaluation"/f"{filename}.json"
            receipt = read(p)
            digest = sha(path/f"{age}.pt")
            assert digest == receipt["checkpoint"] == fit["checkpoints"][str(age)]
            assert sha(p) == scoring["evaluations"][filename]
            by_run[seed,arm,age] = receipt["rows"]
            proof.append(dict(id=filename,weights=digest,evaluation=sha(p),config=fit["config"],
                              progress=fit["progress"]))
    curve = [dict(seed=seed,arm=arm,age=age,decisions=age*DESIGN["rollout_commands"],
                  panel=panel,**score_metrics(courses(by_run[seed,arm,age],panel)))
             for seed in SEEDS for arm in ARMS for age in ages for panel in ("all",*PANELS)]
    areas = []
    for seed in SEEDS:
        for arm in ARMS:
            for panel in ("all",*PANELS):
                sequence = [r["finish_rate"] for r in curve
                            if (r["seed"],r["arm"],r["panel"]) == (seed,arm,panel)]
                areas.append(dict(seed=seed,arm=arm,panel=panel,
                                  normalized_auc=float(np.trapezoid(sequence,ages)/end)))
    pairs = []
    for seed in (*SEEDS,"all"):
        for panel in ("all",*PANELS):
            blocks = SEEDS if seed == "all" else [seed]
            groups = [[r for block in blocks for r in courses(by_run[block,arm,end],panel)] for arm in ARMS]
            pairs.append(dict(seed=seed,panel=panel,**race_outcomes(*groups)))
    frozen = []
    for name,ref in registration["references"].items():
        filename = name.replace("/","-")
        path = source/"evaluation"/f"{filename}.json"
        receipt = read(path)
        assert ref["sha256"] == receipt["checkpoint"] == sha(Path(ref["path"]))
        assert sha(path) == scoring["evaluations"][filename]
        proof.append(dict(id=filename,weights=ref["sha256"],evaluation=sha(path),config=ref["config_sha256"],
                          progress=""))
        for panel in ("all",*PANELS):
            frozen.append(dict(checkpoint=name,panel=panel,**score_metrics(courses(receipt["rows"],panel))))
    pooled = next(r for r in pairs if (r["seed"],r["panel"]) == ("all","all"))
    combined = next(r for r in pairs if (r["seed"],r["panel"]) == ("all","both"))
    signs = [r["delta_pp"] for r in pairs if r["seed"] != "all" and r["panel"]=="all"]
    gate = dict(overall=pooled["delta_pp"]>=8, seeds=sum(s>0 for s in signs)>=2,
                combined=combined["delta_pp"]>=-5)
    write_csv(out/"learning.csv",curve)
    write_csv(out/"areas.csv",areas)
    write_csv(out/"final-pairs.csv",pairs)
    write_csv(out/"frozen.csv",frozen)
    write_csv(out/"manifest.csv",proof)
    save(out/"summary.json",dict(advance=all(gate.values()),gate=gate,overall=pooled,combined=combined,
                                 seed_effects=signs,fit_commands=sum(r["steps"] for r in fits),
                                 worker_seconds=sum(r["wall"] for r in fits),evaluation_commands=scoring["commands"],
                                 evaluation_races=scoring["races"],
                                 receipt_hashes={k:sha(source/k) for k in ("registration.json","fits.json","scoring.json")}))
    plot(curve,pairs,out/"learning-curves.png",ages)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("destination",type=Path)
    ap.add_argument("--source",type=Path)
    args=ap.parse_args()
    publish(args.source or root(),args.destination)
