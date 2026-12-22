"""Render reproducible figures from the published three-part timing experiment."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

HERE = Path(__file__).parent
EVIDENCE = HERE/"evidence"
OUT = HERE/"figures"
SEEDS = tuple(range(7101, 7113))
RUNNERS = ("Relay", "Switch")
TIMES = np.arange(10, 91, 4)/10
COLOURS = ("#007768", "#7839A9", "#BB480D", "#2356A0")
MINT, VIOLET, ORANGE, BLUE = COLOURS
INK, SOFT, GRID = "#102341", "#415475", "#D6DEEC"
plt.rcParams.update({"font.family":"DejaVu Sans", "text.color":INK, "axes.labelcolor":INK,
                     "axes.spines.top":False, "axes.spines.right":False, "axes.spines.left":False,
                     "axes.edgecolor":GRID, "ytick.color":SOFT, "xtick.color":SOFT,
                     "font.size":12, "axes.axisbelow":True})


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class Tables:
    """Every plotted group is an exact join. Missing and duplicate observations are errors."""
    def __init__(self):
        self.sources = {}

    def read(self, key):
        file = EVIDENCE/(key+".csv")
        self.sources[key] = digest(file)
        with file.open() as stream:
            return list(csv.DictReader(stream))


def pick(rows, **selector):
    return [r for r in rows if all(r[k] == str(v) for k,v in selector.items())]


def one(rows, **selector):
    r, = pick(rows, **selector)
    return r


def series(rows, index, expected, metric):
    values = {float(r[index]):float(r[metric]) for r in rows}
    assert len(values)==len(rows)==len(expected)
    assert set(values)==set(expected)
    array = np.array([values[i] for i in expected])
    assert np.isfinite(array).all()
    return array


def page(section, heading, caption, footer):
    fig = plt.figure(figsize=(16,10))
    fig.add_artist(Rectangle((0,.982),1,.018,fc=INK,transform=fig.transFigure))
    for i,c in enumerate((ORANGE,MINT,VIOLET)):
        fig.add_artist(Rectangle((.06+.027*i,.982),.023,.018,fc=c,transform=fig.transFigure))
    fig.text(.055,.936,"THE  IMPOSSIBLE  OLYMPICS    /    THE TIMING RIVAL     +     "+section,
             color=VIOLET,fontsize=12,weight="bold")
    fig.text(.055,.878,heading,fontsize=26,weight="bold")
    fig.text(.055,.835,caption,color=SOFT,fontsize=13)
    fig.text(.055,.034,footer,color=SOFT,fontsize=11.5)
    return fig


def graph(fig, position, title):
    ax = fig.add_axes(position)
    ax.set_title(title,loc="left",pad=11,color=INK,fontsize=14,weight="bold")
    ax.tick_params(length=0,pad=6)
    ax.grid(axis="y",color=GRID,linewidth=.8)
    return ax


def trajectories(db):
    rows = db.read("exploration/curves")
    updates = np.arange(0,81,5)
    settings = [("state","0.001"),("state","0.0003"),("clock","0.001"),("clock","0.0003")]
    assert len(rows)==len(SEEDS)*len(updates)*len(settings)
    fig = page("01    /    PRACTICE", "What does a rival learn by waiting?",
               "12 PPO seeds per setting   ·   Relay only   ·   256 practice starts   ·   A shorter distance is a stronger attack.",
               "Every five updates, without smoothing. Thin lines show individual seeds. Solid lines show means. The replay reproduced every final policy.")
    for i,(mode,lr) in enumerate(settings):
        x = .056+.226*i
        fig.text(x,.768,("Runner + time" if mode=="state" else "Time only")+"    "+lr,
                 weight="bold",color=COLOURS[i],fontsize=13)
    panels = [("deterministic","Tournament play   /   runner distance, m",1.),
              ("stochastic","Sampled play   /   expected distance, m",1.),
              ("entropy","Uncertainty over announcement times, nats",1.),
              ("distinct","Share of the training table queried, %",100/(768*21))]
    limits = []
    for i,(k,title,factor) in enumerate(panels):
        x,y = .077+.479*(i%2),.472-.325*(i//2)
        ax = graph(fig,[x,y,.385,.214],title)
        for c,(mode,rate) in zip(COLOURS,settings,strict=True):
            group = pick(rows,mode=mode,rate=rate)
            m = factor*np.array([series(pick(group,seed=seed),"update",updates,k) for seed in SEEDS])
            if i<2:
                limits.extend([m.min(),m.max()])
            ax.plot(updates,m.T,color=c,alpha=.13,lw=.9)
            ax.plot(updates,m.mean(0),color=c,lw=2.4)
        ax.set(xlim=(0,80),xticks=np.arange(0,81,20))
        if i>=2:
            ax.set_xlabel("PPO update   ·   2,048 decisions each",labelpad=7)
            ax.set_ylim(bottom=0)
    for ax in fig.axes[:2]:
        ax.set_ylim(min(limits)-.6,max(limits)+.6)
    return fig


def comparison(db):
    scores = db.read("challenge/summary")
    tests = db.read("challenge/benefit")
    seeds = db.read("challenge/seeds")
    fig = page("02    /    CHALLENGE", "Can a rival beat a clock?",
               "512 new starts per walker   ·   12 frozen rivals   ·   Lower runner distance favours the rival. A positive saving favours reading the runner.",
               "Dots in the bottom chart are paired training seeds. Diamonds show means and lines show 97.5% crossed bootstrap intervals. Transfer is descriptive.")
    methods = ["usual","uniform","left","clock","fixed","state-reassigned","state","hindsight"]
    labels = ["Normal time","Uniform draw","First left load","Time PPO","Tuned clock","Reassigned","Sensor PPO","Hindsight*"]
    tones = [SOFT,SOFT,SOFT,BLUE,ORANGE,VIOLET,MINT,SOFT]
    assert len(tests)==4 and len(seeds)==4*len(SEEDS)
    vals = {runner:np.array([float(one(scores,runner=runner,method=k)["metres"])
                            for k in methods]) for runner in RUNNERS}
    vmax = max(max(q) for q in vals.values())*1.18
    for j,runner in enumerate(RUNNERS):
        x = [.182,.627][j]
        ax = graph(fig,[x,.439,.306,.305],runner+("   /   seen in training" if j==0 else "   /   transfer"))
        ax.grid(False)
        ax.grid(axis="x",color=GRID,linewidth=.8)
        ax.set_xlim(0,vmax)
        for y,(v,c) in enumerate(zip(vals[runner],tones,strict=True)):
            ax.barh(y,v,color=c,height=.58,alpha=1. if c!=SOFT else .7)
            ax.text(v+.01*vmax,y,f"{v:.2f}",va="center",color=c,weight="bold",fontsize=11)
        ax.set(yticks=np.arange(len(labels)),yticklabels=labels,ylim=(len(labels)-.4,-.65))
        for tag,c in zip(ax.get_yticklabels(),tones,strict=True):
            tag.set_color(c)
    fig.text(.055,.361,"Runner distance in metres     ·     *Hindsight sees all outcomes before selecting a time. No deployed rival has this information.",color=SOFT)
    ax = graph(fig,[.253,.114,.655,.174],"Metres saved by Sensor PPO over each control")
    ax.grid(False)
    ax.axvline(0,color=INK,ls=(0,(4,4)),lw=1.2)
    notes = []
    for j,runner in enumerate(RUNNERS):
        data = pick(seeds,runner=runner,method="state")
        actual = series(data,"seed",SEEDS,"metres")
        for i,(control,c) in enumerate((("fixed",ORANGE),("state-reassigned",VIOLET))):
            y = 2.25*j+i
            row = one(tests,runner=runner,control=control)
            base = vals[runner][4] if i==0 else series(data,"seed",SEEDS,"reassigned")
            diff = base-actual
            avg,low,high = [float(row[k]) for k in ("benefit","lower","upper")]
            np.testing.assert_allclose(diff.mean(),avg,rtol=0,atol=1e-10)
            ax.scatter(diff,y+np.linspace(-.22,.22,len(diff)),s=22,color=c,alpha=.52)
            ax.plot([low,high],[y,y],color=c,lw=3.3)
            ax.scatter([avg],[y],s=67,marker="D",color=c,zorder=3,edgecolor="white")
            ax.text(1.015,y,f"{avg:+.2f}",transform=ax.get_yaxis_transform(),color=c,va="center",weight="bold")
            notes.append(runner+"  /  "+("Tuned clock" if i==0 else "Reassigned"))
    ax.set(yticks=[0,1,2.25,3.25],yticklabels=notes,ylim=(3.85,-.65))
    return fig


def moments(db):
    timing = db.read("challenge/timing")
    choices = db.read("challenge/frequencies")
    parts = db.read("window/decisions")
    means = db.read("window/means")
    fig = page("03    /    DECISIONS", "When is it worth watching the runner?",
               "Timing is the only weapon. A warning precedes seven seconds at 35% left drive. One announcement allowed, with a choice every 0.4 s.",
               "Bottom row replaces a matched clock with the rival one decision at a time, earliest first. The bars sum to the total gain. At 9 s there is no choice.")
    for j,runner in enumerate(RUNNERS):
        x = .08+.478*j
        fig.text(x,.762,runner+("    /    challenge" if not j else "    /    transfer"),
                 color=VIOLET,weight="bold",fontsize=15)
        curve = series(pick(timing,runner=runner),"announce",TIMES,"metres")
        ax = graph(fig,[x,.562,.373,.132],"Distance if everyone gets this time, m")
        ax.plot(TIMES,curve,"o-",ms=4.6,color=BLUE,lw=2)
        freq = lambda mode: series(pick(choices,runner=runner,method=mode),"announce",TIMES,"share")
        fixed = freq("fixed")
        assert fixed.sum()==1 and fixed.max()==1
        ax.axvline(TIMES[fixed.argmax()],ls="--",color=ORANGE,lw=2)
        ax = graph(fig,[x,.345,.373,.132],"Times chosen by Sensor PPO, %")
        share = freq("state")
        np.testing.assert_allclose(share.sum(),1.,rtol=0,atol=1.e-12)
        ax.bar(TIMES,100*share,color=VIOLET,width=.282)
        ax.axvline(TIMES[fixed.argmax()],ls="--",color=ORANGE,lw=2)
        subset = pick(parts,runner=runner,mode="state",policy="tournament")
        gain = np.mean([series(pick(subset,seed=s),"announce",TIMES[:-1],"gain") for s in SEEDS],axis=0)
        expected = float(one(means,runner=runner,mode="state",policy="tournament")["eligible_gain"])
        np.testing.assert_allclose(gain.sum(),expected,rtol=0,atol=1.e-11)
        ax = graph(fig,[x,.128,.373,.132],f"Contribution to attack, m     /     total   {expected:+.2f}")
        ax.axhline(0,color=SOFT,lw=.7)
        ax.bar(TIMES[:-1],gain,color=np.where(gain>=0,MINT,ORANGE),width=.282)
        ax.set_xlabel("Announcement time, s    ·    dashed line is the tuned clock",labelpad=6,fontsize=11)
    for row in range(3):
        pair = [fig.axes[row],fig.axes[row+3]]
        bottom = min(ax.get_ylim()[0] for ax in pair)
        top = max(ax.get_ylim()[1] for ax in pair)
        for ax in pair:
            ax.set(xlim=(.74,9.26),xticks=np.arange(1,10),ylim=(bottom,top))
    return fig


def draw(out):
    db = Tables()
    for make in (trajectories,comparison,moments):
        fig = make(db)
        fig.savefig(out/f"{make.__name__}.png",dpi=120,metadata={"Software":"The Impossible Olympics"})
        plt.close(fig)
    record = dict(sources=db.sources,plots={p.name:digest(p) for p in sorted(out.glob("*.png"))})
    (out/"receipt.json").write_text(json.dumps(record,indent=2)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write",type=Path)
    a = p.parse_args()
    if a.write:
        a.write.mkdir(parents=True,exist_ok=False)
        draw(a.write)
    else:
        with TemporaryDirectory() as tmp:
            draw(Path(tmp))
            assert (Path(tmp)/"receipt.json").read_bytes()==(OUT/"receipt.json").read_bytes()
            for path in Path(tmp).glob("*.png"):
                assert digest(path)==digest(OUT/path.name)
            print("Timing figures verified")
