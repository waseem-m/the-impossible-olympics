"""Publish compact, checked summaries from the completed A/C receipts."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import fmean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from tier1.common import read, sha, write_csv
from tier1_improvement.fit import ACTOR, AGES, REG
from tier1_improvement.run import identifier, reduce_scores, root

LABELS = {"cell0":"γ .990 · λ .950", "cell1":"γ .998 · λ .950",
          "cell2":"γ .990 · λ .995", "cell3":"γ .998 · λ .995",
          "fresh":"Fresh", "warm":"Warm"}


def plot(path, categories, references):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")
    colors = ("#14736c","#a65523","#4a64aa","#813aa0")
    for row, group in enumerate(("A","C")):
        data = [(key, values) for key, values in categories.items() if key[0] == group]
        for ax, target, title in zip(axes[row], ("metres","time","rate"),
                                     ("Distance (m)","Time upright (s)","20 s finishes (%)")):
            for color, (key, values) in zip(colors, data):
                condition = key[1]
                traces = []
                for series in values:
                    x = [r["decisions"]/1e6 for r in series]
                    y = [r[target] for r in series]
                    traces.append(y)
                    ax.plot(x, y, color=color, alpha=.25, lw=1.1)
                ax.plot(x,np.mean(traces,axis=0), color=color, lw=2, marker="o", ms=3,
                        label=LABELS[condition])
            if row == 1:
                for ref, ls in (("Leap","--"),("Tempo",":")):
                    ax.axhline(references[ref][target], ls=ls, color="#555", alpha=.85, lw=1,
                               label=ref)
            if target == "rate":
                ax.set_ylim(-3,103)
            elif target == "time":
                ax.set_ylim(0,21)
            ax.set_title(title)
            ax.set_xlabel("New training decisions (millions)")
            ax.grid(axis="y", alpha=.18)
            ax.spines[["top","right"]].set_visible(False)
        axes[row,0].set_ylabel(f"Experiment {group}", fontweight="bold")
        axes[row,0].legend(loc="best", fontsize=8)
    fig.suptitle("Biped Earth running • paired development pilots", fontsize=15)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def fall_curves(source, out, runs):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True, layout="constrained")
    palette = ("#14736c","#a65523","#4a64aa","#813aa0")
    frozen = read(source/"frozen.json")
    samples = np.linspace(0, 20, 251)
    for ax, group in zip(axes, ("A", "C")):
        conditions = tuple(dict.fromkeys(r["condition"] for r in runs if r["group"] == group))
        for color, condition in zip(palette, conditions):
            sets = [read(source/"evaluations"/f"{identifier(r)}-age-300.json")["rows"]
                    for r in runs if r["group"] == group and r["condition"] == condition]
            t = np.sort(np.unique([0., 20., *samples, *(r["time"] for rows in sets for r in rows)]))
            trajectories = [[100*fmean(row["survive"] or row["time"] > cut for row in rows)
                             for cut in t] for rows in sets]
            for values in trajectories:
                ax.step(t, values, where="post", color=color, alpha=.25)
            ax.step(t, np.mean(trajectories,axis=0), where="post", color=color, lw=2,
                    label=LABELS[condition])
        for name, ls in (("Leap","--"),("Tempo",":")):
            values = [100*fmean(r["survive"] or r["time"] > cut for r in frozen[name])
                      for cut in samples]
            ax.step(samples, values, where="post", ls=ls, color="#555", label=name)
        ax.set(title=f"Experiment {group} · mandatory final", xlabel="Race time (s)",
               ylim=(-3,103), xlim=(0,20))
        ax.set_xticks((0,5,10,15,20))
        ax.grid(axis="y",alpha=.18)
        ax.spines[["top","right"]].set_visible(False)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Starts still upright (%)")
    fig.savefig(out/"time-to-fall.png", dpi=170)
    plt.close(fig)


def factorial(data):
    final = {(r["seed"],r["condition"]):r for r in data if r["group"]=="A" and r["age"]==300}
    for seed in REG["A_seeds"]:
        for metric in ("rate","time","metres"):
            b,g,l,gl = (final[seed, f"cell{i}"][metric] for i in range(4))
            yield dict(seed=seed, metric=metric, gamma_at_low_lambda=g-b,
                       lambda_at_low_gamma=l-b, interaction=gl-g-l+b,
                       gamma_main=((g-b)+(gl-l))/2, lambda_main=((l-b)+(gl-g))/2)


def readable_rows(path):
    with path.open(newline="") as stream:
        for r in csv.DictReader(stream):
            yield {**r, **{k:int(r[k]) for k in ("age","seed","decisions","finishes","n")},
                   **{k:float(r[k]) for k in ("metres","time","d2","d5","pitch")},
                   "rate":100*int(r["finishes"])/int(r["n"])}


def curves(data, out, frozen):
    by_seed = defaultdict(list)
    for r in data:
        by_seed[r["group"], r["condition"], r["seed"]].append(r)
    stages = defaultdict(list)
    area = []
    for (group, condition, seed), scores in by_seed.items():
        series = sorted(scores, key=lambda r:r["age"])
        assert [r["age"] for r in series] == AGES
        stages[group,condition].append(series)
        auc = {f"average_{k}": float(np.trapezoid([r[k] for r in series], AGES)/300)
               for k in ("metres","time","rate")}
        area.append(dict(group=group, condition=condition, seed=seed, **auc))
    write_csv(out/"curve-area.csv", area)
    plot(out/"learning-curves.png", stages, frozen)


def preflight_summary(rows):
    for name in sorted({r["name"] for r in rows}):
        for event in ("earth","moon_ice"):
            for stochastic in (False,True):
                panel = [r for r in rows if (r["name"],r["event"],r["stochastic"]) ==
                         (name,event,stochastic)]
                commands = sum(r["commands"] for r in panel)
                tail = sum(r["tail_n"] for r in panel)
                yield dict(name=name, event=event, mode="stochastic" if stochastic else "deterministic",
                           **reduce_scores(panel), commands=commands,
                           bound_rate=sum(sum(r["bound"]) for r in panel)/(6*commands),
                           prefall_bound_rate=(sum(sum(r["bound_tail"]) for r in panel)/(6*tail)
                                               if tail else ""),
                           repeated=sum(r["repeated"] for r in panel),
                           mean_height=fmean(r["height"] for r in panel),
                           pitch_rate_rms=fmean(r["pitch_rate_rms"] for r in panel),
                           foot_contact=fmean(r["contact_rate"] for r in panel))


def checks(source, out, complete, preflight):
    frozen = read(source/"frozen.json")
    manifest = []
    states = defaultdict(list)
    for r in complete["runs"]:
        job = identifier(r)
        folder = source/"motor"/job
        states[r["group"],r["seed"]].append(torch.load(folder/"age-000/policy.pt", weights_only=True))
        for age in AGES:
            day = folder/f"age-{age:03}"
            policy, updates = day/"policy.pt", day/"updates.json"
            expect = read(day/"complete.json")
            value = sha(policy)
            assert value == expect["policy"] and sha(updates) == expect["updates"]
            rows = read(updates)
            assert len(rows) == (75 if age else 0)
            path = source/"evaluations"/f"{job}-age-{age:03}.json"
            assert read(path)["checkpoint"] == value
            manifest.append(dict(job=job, age=age, policy=value, log=expect["updates"],
                                 evaluation=sha(path), origin=sha(folder/"origin.json")))
    for (group,_), values in states.items():
        assert len(values) == (4 if group == "A" else 2)
        for k,v in values[0].items():
            if group == "A" or k not in ACTOR:
                assert all(torch.equal(v, x[k]) for x in values[1:])
        if group == "C":
            assert any(not torch.equal(values[0][k], values[1][k]) for k in ACTOR)
    parent = frozen[preflight["parent"]]
    for seed in REG["C_seeds"]:
        comparison = read(source/"evaluations"/f"C-warm-{seed}-age-000.json")["rows"]
        assert [r["trace"] for r in parent] == [r["trace"] for r in comparison]
    write_csv(out/"manifest.csv", manifest)


def publish(source, out):
    complete = read(source/"complete.json")
    preflight = read(source/"preflight.json")
    out.mkdir()
    assert complete["decisions"] == 10800000 and preflight["commands"] <= 600000
    checks(source, out, complete, preflight)
    data = list(readable_rows(source/"per-seed-learning.csv"))
    assert len(data) == 60
    frozen = {name:reduce_scores(scores) for name,scores in read(source/"frozen.json").items()}
    for r in frozen.values():
        r["rate"] = 100*r["finishes"]/r["n"]
    write_csv(out/"frozen.csv", [dict(name=n, **r) for n,r in frozen.items()])
    write_csv(out/"preflight.csv", list(preflight_summary(preflight["measurements"])))
    write_csv(out/"archived-ppo.csv", preflight["historical"])
    write_csv(out/"learning.csv", data)
    write_csv(out/"factorial.csv", list(factorial(data)))
    write_csv(out/"receipts.csv", [dict(receipt=f, sha256=sha(source/f)) for f in
                                 ("registration.json","preflight.json","frozen.json",
                                  "A-selection.json","per-seed-learning.csv","complete.json")])
    curves(data, out, frozen)
    fall_curves(source, out, complete["runs"])


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("destination", type=Path)
    a.add_argument("--source", type=Path)
    args = a.parse_args()
    publish(args.source or root(), args.destination.resolve())
