"""One teaching slide with paired practice seeds and reported development rates."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

HERE = Path(__file__).parent
FIGURE = HERE/"figures/rematch.png"
DARK, MEDIUM, LINE = "#102341", "#455977", "#d6deea"
COLOURS = ("#bc4a0a", "#275ea7", "#007766", "#7839a9")
TAGS = ("ppo","copy","anchor","ppd")
NAMES = ("PPO","Copy","PPO + KL","PPD")
RANGE = tuple(range(86426,86434))


def read(path):
    with (HERE/"evidence"/path).open() as f:
        return list(csv.DictReader(f))


def series(source, age, method):
    case = age+"-"+method
    results = {int(r["practice"]):int(r["passes"])/int(r["n"]) for r in source
               if r["method"] == case and r["course"] == "pooled"}
    assert set(results) == set(RANGE)
    return [100*results[k] for k in RANGE]


def render(target):
    rows = read("rematch-exam/by_seed.csv")
    stats = read("rematch-exam/summary.csv")
    logs = read("rematch/practice.csv")
    early, = [100*int(r["passes"])/int(r["n"]) for r in rows
              if r["method"]=="early" and r["course"]=="pooled"]
    plt.rcParams.update({"font.family":"DejaVu Sans", "text.color":DARK, "axes.labelcolor":DARK,
                         "axes.spines.top":False, "axes.spines.right":False, "axes.spines.left":False,
                         "axes.edgecolor":LINE, "ytick.color":MEDIUM, "xtick.color":DARK,
                         "font.size":12, "axes.axisbelow":True})
    fig = plt.figure(figsize=(13.3333334,7.5), dpi=144, facecolor="white")
    fig.text(.052,.91,"THE IMPOSSIBLE OLYMPICS    /    SPRING    +    RECOVERY", color=COLOURS[2],
             weight="bold",size=12)
    fig.text(.05,.816,"An earlier self can rescue a struggling hurdler", weight="bold", size=26)
    a = fig.add_axes([.09,.22,.415,.44])
    b = fig.add_axes([.60,.22,.35,.44])
    fig.text(.05,.713,"How often did Spring finish legally?", fontsize=15, weight="bold")
    fig.text(.554,.713,"How much did its policy change?", fontsize=15, weight="bold")
    a.grid(axis="y",color=LINE)
    a.set_ylim(38,105)
    a.set_yticks([40,60,80,100])
    a.yaxis.set_major_formatter(PercentFormatter(100))
    a.set_xlim(-.4,3.46)
    a.tick_params(length=0, pad=9)
    a.set_xticks(range(4), NAMES)
    a.axhline(early, color=MEDIUM, lw=1.6, ls=(0,(4,3)))
    a.text(1.98,early-5.6,"Rewind   %.1f%%"%early, fontsize=11, color=MEDIUM, ha="center",
           bbox=dict(facecolor="white",edgecolor="none",pad=1.5))
    b.grid(axis="y",color=LINE)
    b.tick_params(length=0, pad=8)
    b.set_xlabel("Practice decisions",labelpad=8)
    b.set_xticks([4,8,12,16],["8k","16k","25k","33k"])
    b.set_yscale("log")
    b.set_ylim(.016,5)
    b.set_yticks([.03,.1,.3,1.,3.], ["0.03", "0.1", "0.3", "1", "3"])
    b.set_xlim(.6,19.4)
    b.set_ylabel("Mean KL from Early  ·  log scale",fontsize=11)
    rates = np.array([series(rows,"late",k) for k in TAGS])
    for seed_scores in rates.T:
        a.plot(range(4), seed_scores, alpha=.84, lw=1.2, color="#aabacc",zorder=1)
    for i,(k,col,rate) in enumerate(zip(TAGS,COLOURS,rates,strict=True)):
        ref, = [int(r["passes"])/int(r["n"])*100 for r in stats
                if r["method"]=="late-"+k and r["course"]=="pooled"]
        np.testing.assert_allclose(rate.mean(),ref,rtol=0,atol=1e-8)
        a.scatter([i]*8,rate,edgecolors="white",lw=1,color=col,s=62,zorder=3)
        a.plot([i-.19,i+.19],[ref]*2,color=col,lw=3.1,zorder=4)
        a.text(i,100.6,f"{ref:.1f}%",ha="center",color=col,weight="bold",size=13)
        history = []
        for update in range(1,17):
            vals = [float(r["kl"]) for r in logs if r["run"].startswith("late-"+k+"-")
                    and int(r["rollout"])==update]
            assert len(vals)==8
            history.append(np.mean(vals))
        b.plot(range(1,17),history,color=col,lw=2.4)
        b.scatter(16,history[-1],s=32,color=col,edgecolor="white",zorder=3)
        b.text(16.5,history[-1]*[1.,1.,.76,1.25][i],NAMES[i],fontsize=11,color=col,
               weight="bold",va="center")
    fig.text(.05,.070,"Eight paired practice seeds from one late checkpoint. Each line on the left joins the same seed.",
             color=DARK,size=12,weight="bold")
    fig.text(.05,.032,"48 matched starts on each of two courses. The dashed line deploys the earlier teacher with no further learning.",
             color=MEDIUM,size=11)
    fig.savefig(target, metadata={"Software":"Olympic Academy"})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    args = p.parse_args()
    if args.write:
        FIGURE.parent.mkdir(exist_ok=True)
        if FIGURE.exists():
            raise FileExistsError(FIGURE)
        render(FIGURE)
    with TemporaryDirectory() as d:
        path = Path(d)/"figure.png"
        render(path)
        assert path.read_bytes() == FIGURE.read_bytes()
    print("Figure checked against per-seed development records and 512 practice summaries.")
