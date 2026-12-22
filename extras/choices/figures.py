"""Publication figures from the locked terminal ledgers. No outcome selection."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from choices import access
from rival.figures import (BLUE, GRID, INK, MINT, ORANGE, SOFT, VIOLET, digest, graph, one,
                           page, pick, plt, series, SEEDS)

BASE = Path(__file__).parent
DEST = BASE/"figures"
NAMES = {"reached":"Feedback", "exact":"Exact gradient", "parent":"Original PPO",
         "extra320":"Extra PPO", "bridge":"Feedback + exact"}
TINTS = dict(parent=BLUE, extra320=ORANGE, exact=VIOLET, reached=MINT, bridge=SOFT)
COMPARATORS = ("parent","extra320","exact")
PANEL = (*COMPARATORS,"reached")


class Evidence:
    def __init__(self):
        self.inputs = {}

    def load(self,name):
        src = BASE/"evidence"/(name+".csv")
        self.inputs[name] = digest(src)
        with src.open() as f:
            return list(csv.DictReader(f))


def gains(db):
    primary = db.load("summary/primary")
    games = db.load("summary/games")
    records = pick(db.load("summary/seeds"),runner="leg")
    fig = page("ALTERNATIVE DECISIONS", "The rival improves by replaying choices it skipped",
               "The athlete is Relay. Each of 12 PPO rivals has a student. The student sees all 21 outcomes during practice only.",
               "Development results on 1,024 unseen starts. Intervals resample both training seeds and starts, with the same pairing in every draw.")
    ax = graph(fig,[.16,.435,.345,.295],"Metres cut from Relay by the feedback rival")
    ax.grid(False)
    ax.grid(axis="x",color=GRID)
    ax.axvline(0,lw=1.4,color=INK)
    ax.set_xlim(-.04,2.25)
    ax.set_xticks(np.arange(0,2.1,.5))
    ax.set_yticks([2,1,0],[NAMES[k] for k in COMPARATORS])
    ax.set_ylim(-.57,2.59)
    ax.set_xlabel("More favours feedback   →",labelpad=11)
    b = graph(fig,[.567,.435,.38,.295],"Head-to-head choices against each control")
    b.grid(False)
    b.set_xlim(0,100)
    b.set_xticks(np.arange(0,101,25),[f"{i}%" for i in range(0,101,25)])
    b.set_yticks([])
    b.set_ylim(ax.get_ylim())
    b.set_xlabel("Shorter     /     Same distance     /     Longer",labelpad=11)
    curve = lambda key: series(pick(records,method=key),"seed",SEEDS,"metres")
    for y,key in zip((2,1,0),COMPARATORS,strict=True):
        r = one(primary,reference=key)
        gain,lo,hi = [float(r[k]) for k in ("benefit","lower","upper")]
        changes = curve(key)-curve("reached")
        assert len(changes)==12 and np.isclose(changes.mean(),gain)
        ax.scatter(changes,np.linspace(y-.21,y-.08,len(changes)),color=TINTS[key],alpha=.42,s=25)
        ax.plot([lo,hi],[y+.105]*2,color=TINTS[key],lw=3)
        ax.scatter(gain,y+.105,s=116,color=TINTS[key],edgecolors="white",lw=1.6,zorder=4)
        ax.text(gain,y+.256,f"{gain:+.2f} m",ha="center",color=TINTS[key],weight="bold",size=12)
        detail = one(games,runner="leg",student="reached",reference=key)
        pos = 0.
        for tag,col,ink in (("win",MINT,"white"),("tie","#dae3ed",INK),("loss",ORANGE,"white")):
            fr = int(detail[tag])/int(detail["n"])*100
            b.barh(y,fr,left=pos,height=.53,color=col)
            b.text(pos+fr/2,y,f"{fr:.1f}%",ha="center",va="center",size=12,weight="bold",color=ink)
            pos += fr
        np.testing.assert_allclose(pos,100)
    fig.text(.056,.308,"Small dots show one paired seed each. Thick lines show 98.33% intervals. All three lower limits exceed zero.",
             fontsize=13,color=SOFT)
    info = db.load("summary/summary")
    for i,tag in enumerate(PANEL):
        val = float(one(info,method=tag,runner="leg")["metres"])
        x = .059+i*.224
        fig.text(x,.208,NAMES[tag],color=TINTS[tag],weight="bold",fontsize=14)
        fig.text(x,.141,f"{val:.2f} m",fontsize=26,weight="bold")
    fig.text(.057,.09,"Mean distance left to the runner. Lower is better for the rival. A shared test start is counted once per paired seed.",
             fontsize=12.5,color=SOFT)
    return fig


def deployment(db):
    stats = pick(db.load("summary/summary"),runner="leg")
    aux = pick(db.load("cut/exam/scores"),rule="raw")
    fig = page("CHOOSING VS SAMPLING","The feedback rival loses its lead when it samples",
               "Each rival announces once. Small chances of an early call accumulate across a race. Lower distance helps the rival.",
               "Relay  /  12 paired seeds, 1,024 starts. Sampled distances integrate over the whole stopping distribution without Monte Carlo noise.")
    ax = graph(fig,[.095,.38,.48,.35],"Mean distance left to Relay (metres)")
    ax.set_xticks(range(3),["Choose","Sample","Sharpen, then sample"])
    ax.set_xlim(-.16,2.31)
    vals = {}
    for key in PANEL:
        r = one(stats,method=key)
        y = [float(r[m]) for m in ("metres","expected","calibrated")]
        vals[key] = y
        ax.plot(range(3),y,color=TINTS[key],marker="o",ms=9,lw=2.35,label=NAMES[key])
        for j in (0,2):
            ax.text(j-.04 if j==0 else j+.05,y[j],f"{y[j]:.2f}",color=TINTS[key],size=10,
                    ha="right" if j==0 else "left",va="center",weight="bold")
    ax.set_xlim(-.32,2.31)
    ax.set_ylim(35.95,40.95)
    ax.text(1,vals["reached"][1]+.23,f'{vals["reached"][1]:.2f}',ha="center",color=MINT,weight="bold")
    ax.legend(loc="upper left",frameon=True,facecolor="white",edgecolor="none",framealpha=1.,fontsize=10.5)
    b = graph(fig,[.712,.38,.221,.35],"Chance of the same call")
    b.grid(False)
    b.set_yticks([3,2,1,0],[NAMES[k] for k in PANEL])
    b.set_xticks([0,50,100],["0","50%","100%"])
    b.set_xlim(0,103)
    for i,key in zip((3,2,1,0),PANEL,strict=True):
        p = float(one(aux,method=key)["probability"])*100
        b.barh(i,p,height=.59,color=TINTS[key])
        b.text(p-3,i,f"{p:.1f}%",color="white",ha="right",va="center",weight="bold")
    messages = ["Choose the more likely action at each step. Feedback leaves Relay the least distance on average.",
                "Sample from the raw policy. Feedback makes the same call as its deterministic version less than half the time.",
                "Sharpen the probabilities using a practice-only temperature. This preserves every deterministic decision."]
    for i,note in enumerate(messages):
        y = .243-.071*i
        fig.text(.06,y,str(i+1).zfill(2),size=14,weight="bold",color=MINT)
        fig.text(.102,y,note,size=13.2,color=INK)
    return fig


def render(dest):
    db = Evidence()
    for fn in (gains,deployment):
        fig = fn(db)
        fig.savefig(dest/f"{fn.__name__}.png",dpi=120,metadata={"Software":"Impossible Olympics"})
        plt.close(fig)
    files = {p.name:digest(p) for p in sorted(dest.glob("*.png"))}
    with (dest/"receipt.json").open("x") as f:
        json.dump(dict(sources=db.inputs,figures=files),f,indent=2)
        f.write("\n")


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--write",type=Path)
    args = p.parse_args()
    if args.write:
        args.write.mkdir(exist_ok=False,parents=True)
        render(args.write)
    else:
        with TemporaryDirectory() as d:
            render(Path(d))
            for item in Path(d).iterdir():
                assert (DEST/item.name).read_bytes()==item.read_bytes(),item.name
        print("Decision figures verified")
