"""Show cost and checkpoint sensitivity, separating individual histories from graduates."""
from argparse import ArgumentParser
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

BASE = Path(__file__).parent
ROOT = BASE/"evidence/budget"
OUT = BASE/"figures/budget"
ARMS = ("direct","ramp","academy","mix","revisit","no-up","run-first")
TAGS = ("Direct","Progressive","Academy","Mixed","Refreshers","No vertical","Run first")
INK,SOFT,GRID = "#102341","#415475","#D6DEEC"
ORANGE,MINT,VIOLET,BLUE = "#BF500F","#007D70","#753EB0","#0564A8"
plt.rcParams.update({"font.family":"DejaVu Sans","text.color":INK,"axes.labelcolor":INK,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
                     "axes.edgecolor":GRID,"ytick.color":SOFT,"xtick.color":SOFT,
                     "axes.axisbelow":True,"font.size":12})


def read(name):
    with (ROOT/name).open() as stream:
        return list(csv.DictReader(stream))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def by_arm(grads,earlier):
    assert len(grads)==16*len(ARMS) and len(earlier)==len(ARMS)
    items = []
    for a in ARMS:
        chosen, = (r for r in earlier if r["arm"]==a)
        group = sorted([r for r in grads if r["arm"]==a],key=lambda r:int(r["seed"]))
        assert [int(r["seed"]) for r in group]==list(range(3301,3317))
        assert int(chosen["unit"]) in range(0,129,8)
        assert int(chosen["decisions"])==98304*int(chosen["unit"])
        for r in group+[chosen]:
            assert int(r["all144"])==int(r["visitor48"])+int(r["fresh96"])
            assert 0<=int(r["visitor48"])<=48 and 0<=int(r["fresh96"])<=96
        final = group[int(chosen["seed"])-3301]
        if int(chosen["unit"])==128:
            assert final["all144"]==chosen["all144"]
        items.append((chosen,group,final))
    return items


def draw(folder):
    inputs = ("graduates.csv","selected.csv","spring.csv")
    students = by_arm(*map(read,inputs[:2]))
    career = read(inputs[-1])
    assert [int(r["check"]) for r in career]==sorted([960,*range(0,1793,128)])
    u = np.array([int(r["decisions"]) for r in career])
    assert [8650752+int(r["check"])*4096 for r in career]==u.tolist()
    y = np.array([int(r["all144"]) for r in career])
    assert ((0<=y)&(y<=144)).all()
    fig = plt.figure(figsize=(16,10))
    fig.add_artist(Rectangle((0,.982),1,.018,fc=INK,transform=fig.transFigure))
    for i,c in enumerate((ORANGE,MINT,VIOLET)):
        fig.add_artist(Rectangle((.06+.027*i,.982),.023,.018,fc=c,transform=fig.transFigure))
    fig.text(.055,.936,"THE  IMPOSSIBLE  OLYMPICS     /     HURDLES     +     HISTORICAL CHECKPOINTS",
             color=VIOLET,fontsize=12,weight="bold")
    fig.text(.055,.88,"Spring finished 11 races, then 137, then 75",weight="bold",fontsize=26)
    fig.text(.055,.837,"Legal finishes in the same 144 starts   ·   Three physical hurdles over 24 metres   ·   Falls, contacts and timeouts stay in the denominator.",
             color=SOFT,fontsize=13)
    ax = fig.add_axes([.09,.523,.837,.202])
    ax.set_title("Spring    /    One hurdle specialist, including inherited practice",loc="left",
                 pad=12,fontsize=15,weight="bold",color=INK)
    ax.plot(u/1e6,y,"o-",color=BLUE,lw=2.2,ms=6)
    ax.grid(axis="y",color=GRID)
    ax.tick_params(length=0,pad=7)
    ax.set(xlim=(8.4,16.3),ylim=(0,151),yticks=np.arange(0,145,36),xticks=np.arange(9,17))
    ax.set_xlabel("Cumulative training decisions, millions",labelpad=6)
    for check,label,col,xy,align in [
            (960,"Academy budget",MINT,(12.59,112),"center"),
            (1280,"Classroom pick",VIOLET,(14.33,139),"left"),
            (1792,"Last",ORANGE,(15.87,27),"right")]:
        k, = [i for i,r in enumerate(career) if int(r["check"])==check]
        ax.plot([u[k]/1e6],[y[k]],"o",ms=11,mec="white",mfc=col)
        ax.annotate(f"{label}   {y[k]}",(u[k]/1e6,y[k]),xytext=xy,ha=align,va="center",color=col,
                    weight="bold",arrowprops=dict(arrowstyle="-",color=col,lw=1.5,shrinkB=7),
                    bbox=dict(fc="white",ec="none",pad=1))
    fig.text(.055,.39,"Academy schedules    /    16 independent careers per row",weight="bold",fontsize=15)
    ax = fig.add_axes([.178,.117,.503,.228])
    ax.grid(axis="x",color=GRID,lw=1)
    ax.set(yticks=range(len(ARMS)),yticklabels=TAGS,ylim=(6.6,-.55),xticks=np.arange(0,145,24),xlim=(-2,144))
    ax.tick_params(length=0,pad=8)
    ax.set_xlabel("Legal finishes out of 144",labelpad=6)
    for j,(chosen,group,final) in enumerate(students):
        points = np.array([int(r["all144"]) for r in group])
        ax.scatter(points,j+np.linspace(-.25,.25,16),s=20,color=SOFT,alpha=.5)
        p,q = int(chosen["all144"]),int(final["all144"])
        ax.plot([p,q],[j,j],lw=2,color=MINT)
        ax.plot(q,j,"o",ms=8,mfc=ORANGE,mec="white")
        ax.plot(p,j,"D",ms=6,mfc="white",mec=MINT,mew=1.8)
    fig.text(.728,.326,"Which checkpoint?",weight="bold",fontsize=14)
    fig.text(.728,.283,"•   All graduates at 12.58M",fontsize=12,color=SOFT)
    fig.text(.728,.243,"◇   Pick from the old exam",fontsize=12,color=MINT,weight="bold")
    fig.text(.728,.205,"•   The same student at graduation",fontsize=12,color=ORANGE,weight="bold")
    fig.text(.728,.153,"Picks use the same 17 ages and\n24 old starts for every schedule.",fontsize=11.4,color=SOFT)
    fig.text(.055,.027,"Spring trained with different rewards and sensors. Only the decision count is matched. Curriculum, design search and selection history differ.",
             color=SOFT,fontsize=11.5)
    image = folder/"three-ages.png"
    fig.savefig(image,dpi=120,metadata={"Software":"The Impossible Olympics"})
    plt.close(fig)
    receipt = dict(files={f:digest(ROOT/f) for f in inputs},output=digest(image))
    (folder/"plot.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--write",type=Path)
    a = p.parse_args()
    if a.write:
        a.write.mkdir(parents=True,exist_ok=False)
        draw(a.write)
    else:
        with TemporaryDirectory() as tmp:
            draw(Path(tmp))
            for f in ("three-ages.png","plot.json"):
                assert digest(Path(tmp)/f)==digest(OUT/f)
            print("Historical figure verified")
