"""Classroom figures from complete score tables. Uniform axes, individual seeds, no smoothing."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

HERE = Path(__file__).parent
ROOT = HERE/"evidence"
SHORT = ROOT/"races/summary"
LONG = ROOT/"length/summary"
PRIMARY = ROOT/"study/summary"
OLD = HERE.parent/"academy/evidence/summary"
LABEL = {"direct":"Direct", "progressive":"Progressive", "plain":"Academy", "coach":"Memory Coach",
         "recent":"Recent", "review":"Review", "late":"Late", "fresh":"Fresh",
         "extended":"Long Academy", "extended-coach":"Long Coach", "ramp":"Progressive",
         "academy":"Academy", "mix":"Mixed", "revisit":"Refreshers", "no-up":"No vertical",
         "run-first":"Run first"}
TEAL,INDIGO,PINK,ORANGE,BLUE,VIOLET,OLIVE = "#007D70","#263A88","#AC365B","#BF500F","#0564A8","#753EB0","#786417"
INK,SOFT,HAZE,GRID = "#102341","#415475","#F3F6FC","#D6DEEC"
COLOUR = dict(direct=ORANGE,progressive=TEAL,plain=BLUE,coach=VIOLET,recent=INDIGO,
              review=PINK,late=OLIVE,fresh=SOFT,extended=TEAL,ramp=TEAL,academy=BLUE,
              mix=INDIGO,revisit=PINK,**{"extended-coach":PINK,"no-up":VIOLET,"run-first":OLIVE})
STUDY = ("plain","coach","recent","review","late")
FIELD = ("direct","progressive",*STUDY)
LENGTH = ("direct","progressive","plain","extended","coach","extended-coach")
HISTORY = ("direct","ramp","academy","mix","revisit","no-up","run-first")
BASE = tuple(range(4101,4117))
CHECKS = (3,4,12,20,28,36,52,64,80,96,112,128)
AGES = tuple(sorted(set(range(0,129,8))|set(CHECKS)))
DECISIONS = 98304
plt.rcParams.update({"font.family":"DejaVu Sans", "text.color":INK, "axes.labelcolor":INK,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
                     "axes.edgecolor":GRID,"ytick.color":SOFT,"xtick.color":SOFT,"axes.axisbelow":True})


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def stamp(path):
    return sha256(path.read_bytes()).hexdigest()


def cover(tag,heading,caption,foot):
    fig = plt.figure(figsize=(16,10),facecolor="white")
    fig.add_artist(Rectangle((0,.982),1,.018,fc=INK,transform=fig.transFigure))
    for i,c in enumerate((ORANGE,TEAL,VIOLET)):
        fig.add_artist(Rectangle((.06+.027*i,.982),.023,.018,fc=c,transform=fig.transFigure))
    fig.text(.055,.936,"THE  IMPOSSIBLE  OLYMPICS     /     "+tag.upper(),fontsize=12,
             color=VIOLET,weight="bold")
    fig.text(.055,.879,heading,fontsize=26,weight="bold")
    fig.text(.055,.835,caption,fontsize=13,color=SOFT)
    fig.text(.055,.036,foot,fontsize=11.5,color=SOFT)
    return fig


def cube(rows,arms,seeds,units,metric,cap):
    """Rows must be a complete Cartesian product. No averaging over available cases."""
    by_key = {}
    for v in rows:
        k = v["arm"],int(v["seed"]),int(v["unit"])
        if k[2] not in units:
            continue
        assert k not in by_key, k
        by_key[k] = float(v[metric])
    assert len(by_key)==len(arms)*len(seeds)*len(units)
    arr = np.array([[[by_key[a,s,u] for u in units] for s in seeds] for a in arms])
    assert np.all((arr>=0)&(arr<=cap))
    return arr


def scale_bound(array,cap):
    """Absolute scales include zero and every individual trajectory, even an outlier."""
    choices = np.array([.025,.05,.1,.25,.5,.75,1.0])*cap
    return next(x for x in choices if x>=array.max()-1e-12)


def curves(arms,seedlist,x,grid,metrics,legends,foot,label,subtitle,heading,caption,ticks,tag):
    assert len(arms)==len(legends)
    fig = cover(tag,heading,caption,foot)
    height = .614/len(arms)
    for j,(_,cap,is_rate) in enumerate(metrics):
        xx = .207+.368*j
        top = scale_bound(grid[j],cap)
        locs = [0.,top/2,top]
        left = f"0–{top*100:g}%" if is_rate else f"0–{top:g}"
        fig.text(xx,.773,metrics[j][0]+"   ·   "+left,color=SOFT,fontsize=12.3,weight="bold")
        for i,a in enumerate(arms):
            tone = COLOUR[a]
            base = .75-(i+1)*height+.008
            middle = base+.38*height
            if j==0:
                fig.text(.055,middle+.009,LABEL[a],weight="bold",fontsize=13,color=tone,va="center")
                fig.text(.055,middle-.015,legends[i],color=SOFT,fontsize=10.5,va="center")
            ax = fig.add_axes((xx,base,.307,height*.76),facecolor=HAZE)
            z = grid[j][i]
            assert z.shape==(len(seedlist),len(x))
            ax.set_ylim(-top*.055,top*1.055)
            ax.set_xlim(x[0],x[-1])
            ax.set_xticks(ticks)
            ax.set_yticks(locs)
            ax.set_yticklabels([left.split("–")[0],"",left.split("–")[1]],fontsize=9.5)
            ax.tick_params(axis="both",length=0,pad=5,labelbottom=i==len(arms)-1)
            ax.grid(axis="x",color=GRID,lw=.8)
            ax.axhline(0,color=GRID,lw=1)
            for row in z:
                ax.plot(x,row,color=tone,alpha=.18 if len(seedlist)>=8 else .31,lw=1.05)
            center = z.mean(0)
            ax.plot(x,center,color=tone,lw=2.05,marker="o",ms=2.8,clip_on=False)
            value = f"{center[-1]*100:.1f}%" if is_rate else f"{center[-1]:.2f}"
            fig.text(xx+.317,middle,value,va="center",fontsize=11,weight="bold",color=tone)
            if i==len(arms)-1:
                ax.set_xlabel(label,fontsize=11.5,labelpad=6)
    fig.text(.055,.773,subtitle,fontsize=12.3,color=SOFT,weight="bold")
    return fig


def racing(mode):
    if mode=="history":
        arms,ages,seeds = HISTORY,tuple(range(0,129,8)),tuple(range(3301,3317))
        rows = [r for r in read(OLD/"cells.csv") if r["skill"]=="race"]
        assert all(int(r["n"])==(96 if int(r["unit"]) in (64,128) else 24) for r in rows)
        label = "Earlier Academy   /   development evidence"
        heading = "What did the original curricula teach?"
        title = "16 paired students per method. Each thin line follows one training seed. Bold lines show the mean."
        bottom = "24 starts per checkpoint, 96 at units 64 and 128. The two larger exams can change apparent trends. Includes every unsuccessful run."
    elif mode=="long":
        arms,ages = LENGTH,tuple(range(0,257,16))
        rows = read(LONG/"curves.csv")
        seeds = tuple(sorted({int(v["seed"]) for v in rows}))
        assert seeds==BASE[:4]
        label = "Longer practice   /   development evidence"
        heading = "How should the athlete spend twice the budget?"
        title = "Four matched seeds. Long Academy and Long Coach double each preparatory lesson. The other two Academy schedules add races."
        bottom = "24 common starts per checkpoint. Thin lines show individual seeds, bold lines show means. Area is the time-averaged legal fraction."
    else:
        assert mode=="race"
        arms,ages,seeds = FIELD,AGES,BASE
        rows = read(SHORT/"curves.csv")
        label = "Matched extension   /   development evidence"
        heading = "Which strategy learns to race?"
        title = "16 matched training seeds. Thin lines follow a seed. Bold lines show the mean. All checkpoints use the same 24 starting states."
        bottom = "Area is the time-averaged legal fraction. Count hurdles until the first failure. The separate graduation exam uses 96 starts."
    if mode!="history":
        assert all(int(v["n"])==24 and int(v["steps"])==DECISIONS*int(v["unit"]) for v in rows)
    rates = cube(rows,arms,seeds,ages,"success",1)
    jumps = cube(rows,arms,seeds,ages,"prefix",3)
    assert np.all(rates*3<=jumps+1e-6)
    legends = []
    for i,arm in enumerate(arms):
        if mode=="history":
            count = round(rates[i,:,-1].sum()*96)
            legends.append(f"{count} / {96*len(seeds):,} final")
        else:
            area = np.trapezoid(rates[i].mean(0),x=ages)/ages[-1]
            legends.append(f"{area:.2%} area")
    return curves(arms,seeds,ages,[rates,jumps],[("Legal finishes",1,True),("Consecutive legal hurdles",3,False)],
                  legends,bottom,"Practice units   ·   98,304 actions each","STRATEGY",heading,title,
                  range(0,ages[-1]+1,ages[-1]//4),label)


def learning():
    rows = read(PRIMARY/"cells.csv")
    start = {}
    for skill in ("stand","recover","run"):
        use = [r for r in rows if r["skill"]==skill]
        assert all(int(v["n"])==24 for v in use)
        start[skill] = cube(use,STUDY,BASE,CHECKS,"success",1)
    losses = read(PRIMARY/"retention.csv")
    legends = []
    for i,a in enumerate(STUDY):
        group = [r for r in losses if r["arm"]==a and r["skill"]=="stand"]
        assert sorted(int(v["seed"]) for v in group)==list(BASE)
        total = sum(int(r["acquired"]) for r in group)
        count = sum(int(r["severe"]) for r in group)
        legends.append(f"{count} severe   /   {total} learnt")
    first = curves(STUDY,BASE,CHECKS,[start["stand"],start["run"]],
                   [("Standing",1,True),("Running",1,True)],legends,
                   "Severe loss requires a fall from at least 18 to at most 6 passes. Running is a separate command. Each checkpoint uses 24 paired starts.",
                   "Practice units   ·   98,304 actions each","BALANCE LOSS",
                   "Can the athlete still stop when asked?",
                   "16 paired training seeds. A thin line follows one student. Bold lines show the mean. Each pair answers both commands.",
                   [3,32,64,96,128],"Memory Coach   /   development evidence")
    second = curves(STUDY,BASE,CHECKS,[start["stand"],start["recover"]],
                    [("Standing",1,True),("After a surprise push",1,True)],legends,
                    "Each test uses 24 matched starts. A push tests recovery after a disturbance. Retaining the original quiet posture might only help the first test.",
                    "Practice units   ·   98,304 actions each","BALANCE LOSS",
                    "Does memory protect against a push?",
                    "The same 16 seeds face both conditions. Thin lines follow one student. Bold lines show the mean.",
                    [3,32,64,96,128],"Memory Coach   /   development evidence")
    return first,second


def transfer():
    rows = read(SHORT/"transfer.csv")
    arms = ("fresh",*FIELD)
    steps = (0,16,32,48)
    long_rows = [dict(arm=r["arm"],seed=r["seed"],unit=s,
                      success=r[f"success_{s}"],prefix=r[f"prefix_{s}"]) for r in rows for s in steps]
    grids = [cube(long_rows,arms,BASE,steps,k,c) for k,c in (("success",1),("prefix",3))]
    legends = [f"{100*np.trapezoid(z.mean(0),x=steps)/48:.2f}% area" for z in grids[0]]
    return curves(arms,BASE,steps,grids,[("Legal finishes",1,True),("Consecutive legal hurdles",3,False)],legends,
                  "16 seeds, 48 starts. Earlier training cost 6,291,456 actions per athlete except Fresh. Area averages the legal fraction over extra practice.",
                  "Added slots   ·   32,768 actions each","STARTING POLICY",
                  "Can the halfway actor learn hurdles on its own?",
                  "Only the mean controller carries over. Each athlete gets a new critic, optimizer and exploration spread. Thick lines are means.",
                  steps,"Transfer   /   development evidence")


def write(name,fig,dest):
    path = dest/(name+".png")
    if path.exists():
        raise FileExistsError(path)
    fig.savefig(path,dpi=130,metadata={"Software":"The Impossible Olympics"})
    plt.close(fig)
    return stamp(path)


def make(mode,dest):
    dest.mkdir(exist_ok=False,parents=True)
    if mode=="memory":
        plots = dict(zip(("commands","push"),learning(),strict=True))
    elif mode=="race":
        plots = {"race":racing("race"),"transfer":transfer()}
    else:
        plots = {mode:racing(mode)}
    hashes = {name:write(name,fig,dest) for name,fig in plots.items()}
    (dest/"figures.json").write_text(json.dumps(dict(source=stamp(Path(__file__)),
        files=hashes),indent=2)+"\n")


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("mode",choices=["history","race","memory","long"])
    p.add_argument("output",type=Path)
    a = p.parse_args()
    make(a.mode,a.output)
