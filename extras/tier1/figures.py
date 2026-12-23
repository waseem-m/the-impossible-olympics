"""Draw print figures from the public score tables. No simulation or model imports."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

HOME = Path(__file__).resolve().parent
INK, NOTE, TICK, TEAL, OCHRE, BLUE, GREY = (
    "#122944", "#455b70", "#d3dfe7", "#00766a", "#ae440d", "#2b5c9b", "#c6d2da")
plt.rcParams.update({"font.family":"Lato", "text.color":INK, "font.size":12,
    "axes.labelcolor":INK, "xtick.color":NOTE, "ytick.color":INK, "axes.edgecolor":TICK,
    "axes.spines.left":False,"axes.spines.top":False,"axes.spines.right":False,
    "xtick.major.size":0,"ytick.major.size":0,"figure.facecolor":"#ffffff"})


def csv_rows(fn):
    with fn.open() as f:
        return list(csv.DictReader(f))


def canvas(title, subtitle, h=6.2):
    fig = plt.figure(figsize=(12,h))
    fig.text(.022,.917,title,fontsize=21,weight="heavy")
    fig.text(.022,.855,subtitle,fontsize=13,color=NOTE)
    return fig


def finish(fig, target, tag, note):
    fig.text(.022,.02,note,fontsize=11,color=NOTE,va="bottom")
    fig.savefig(target/f"{tag}.png",dpi=170,metadata={"Software":"The Impossible Olympics"})
    plt.close(fig)


def recovery(target):
    data = csv_rows(HOME.parent/"standard/evidence/tables/units.csv")
    fig = canvas("When does an earlier version make a useful teacher?",
                 "Legal finishes across three hurdle courses. Each circle averages one career. Diamonds show group means.")
    for j,(study,label,n) in enumerate((("repeat","Six fixed-age specialists",6),
                                        ("archive","Four confirmed declines",4))):
        ax = fig.add_axes([.115+j*.49,.17,.34,.555])
        ax.set_title(label,fontsize=15,weight="bold",pad=12,color=INK,loc="left")
        ax.set_xlim(-1.5,65)
        ax.set_ylim(5.55,-.55)
        ax.set_yticks(range(6),["Earlier","Later","PPO","Copy","PPO + KL","PPO + PPD"])
        ax.set_xticks(range(0,61,15))
        ax.xaxis.set_major_formatter(PercentFormatter(100))
        ax.grid(axis="x",color=TICK,linewidth=.8,zorder=-1)
        ax.axhline(1.5,color=TICK,lw=1)
        colors=[INK,INK,OCHRE,TEAL,BLUE,BLUE]
        for i,method in enumerate(("early","late","ppo","copy","anchor","ppd")):
            ys = np.array([float(r["success"])*100 for r in data if (r["group"],r["panel"],r["role"],r["method"])
                           == (study,"mean","last",method)])
            assert len(ys)==n
            ax.scatter(ys,i+np.linspace(-.22,.22,n),s=44,fc="white",ec=colors[i],lw=1.4,zorder=3)
            ax.scatter(ys.mean(),i,marker="D",s=80,c=colors[i],edgecolor="white",linewidth=.9,zorder=4)
            ax.text(66,i,f"{ys.mean():.1f}%",va="center",fontsize=11,weight="bold",color=colors[i])
    finish(fig,target,"recovery","Earlier and later snapshots each ran 288 races. Each continuation averaged four matched practices per original career.")


def transfer(data,target):
    rows = csv_rows(data/"transfers.csv")
    fig = canvas("The same score can hide different failures",
                 "Each row pairs a familiar course with one change for the same frozen athlete on the same 96 starts.")
    ax = fig.add_axes([.22,.16,.72,.555])
    colors = (TEAL,OCHRE,BLUE,GREY)
    labels = ("Passed both","Lost a pass","Gained a pass","Failed both")
    for i,label in enumerate(labels):
        ax.scatter([],[],s=82,marker="s",color=colors[i],label=label)
    ax.legend(loc="lower left",bbox_to_anchor=(-.015,1.02),frameon=False,ncol=4,columnspacing=1,
              handlelength=1,handletextpad=.3,borderpad=0)
    notes, y = [], []
    for j,(tag,athlete) in enumerate((("biped-living","Spring"),("cat-living","Vault"))):
        for i,shift in enumerate(("height","spacing","both")):
            row, = [r for r in rows if r["group"]==tag and r["arm"]=="parent" and r["shift"]==shift]
            a = [int(row[k]) for k in ("preserved","lost","gained","neither")]
            assert sum(a)==96
            here = 3.4*j+i
            notes.append(athlete+"   /   "+("Heights","Spacing","Both")[i])
            y.append(here)
            left,offset=0,0
            for q,(v,c) in enumerate(zip(a,colors)):
                if v:
                    ax.barh(here,v,left=left,height=.64,color=c,edgecolor="white",linewidth=.8)
                    ax.text(left+v/2,here,str(v),color="white" if q!=3 else INK,
                            fontsize=10 if v<=3 else 12,weight="bold",ha="center",va="center")
                left+=v
            ax.text(97, here,f"{a[0]+a[2]}",ha="left",va="center",weight="heavy")
    ax.set_yticks(y,notes)
    ax.set_xticks([0,24,48,72,96])
    ax.set_xlim(0,96)
    ax.set_ylim(5.99,-.63)
    ax.text(97,-.65,"Pass",ha="left",fontsize=11,color=NOTE,weight="bold")
    finish(fig,target,"transfer_pairs","The number at right counts passes on the changed course. The Cat and Biped raced different courses under ordinary physics.")


def restore_cat(data,target):
    book = json.loads((data/"results.json").read_text())["cat-sd1"]
    fig=canvas("An earlier gait can restore a Cat’s hurdle performance",
               "Seven bars over 80 m. All athletes receive the same fixed height reading of 26 cm.")
    ax=fig.add_axes([.19,.18,.735,.56])
    ax.set_yticks(range(5),["Early / rollback","Late","Continue PPO","PPO + KL","Copy"])
    ax.set_xticks([0,20,40,60,80,100])
    ax.xaxis.set_major_formatter(PercentFormatter(100))
    ax.set_xlim(0,100)
    ax.set_ylim(4.58,-.58)
    ax.grid(axis="x",color=TICK,linewidth=.8,zorder=-1)
    ax.axhline(1.5,color=TICK,lw=1.)
    for i,(name,c) in enumerate(zip(("early","late","ppo","kl","copy"),(INK,INK,OCHRE,TEAL,BLUE))):
        values=book["levels"][name]["ordinary"]
        a=values["all"]
        ax.barh(i,100*a["legal"],color=c,height=.57,zorder=2)
        ax.text(100*a["legal"]+1.25,i,f"{a['finishes']} / {a['n']}",va="center",weight="bold")
        seed_rates=[v["legal"]*100 for k,v in values.items() if k!="all"]
        if i>1:
            assert len(seed_rates)==4
            ax.scatter(seed_rates,i+.31+np.linspace(-.058,.075,len(seed_rates)),s=37,
                       edgecolor="white",facecolor=INK,lw=.8,zorder=3)
    finish(fig,target,"rescue","Each snapshot raced once per start. Each dot represents one of four continuations on those 96 starts, all from one Late policy.")


def laws(tables, target):
    reports = json.loads((tables / "results.json").read_text())
    fig = canvas("Which training holds up when a physical law changes?",
                 "Mean distance after 20 seconds, in metres. Every start counts. Marks compare schools within a body.")
    labs = ("Earth", "Weak leg, 7 s", "Weak leg, 20 s", "Five changing races", "Three altered laws", "All nine races")
    order = ("earth", "to_leg", "leg", "dynamic", "altered", "nine")
    for i,(body,sport) in enumerate((("cat","Cat"), ("biped","Biped"))):
        ax = fig.add_axes([.185+i*.41,.17,.36,.59])
        lev = reports[body+"-running"]["levels"]
        values = np.array([[lev[m][g]["all"]["metres"] for g in order] for m in ("T1","T5","T6")])
        y = np.arange(len(order))
        ax.axhspan(2.52,3.48,color="#edf5f4")
        ax.hlines(y, values.min(0), values.max(0), color="#adbfc9", lw=2, zorder=2)
        ax.set_yticks(y,labs if not i else [""]*len(order))
        ax.set_ylim(len(order)-.5,-.5)
        ax.tick_params(axis="y",pad=10)
        ax.set_title(sport,weight="bold",loc="left",pad=8,color=INK,fontsize=14)
        for dy,v,m,c,tag in zip((-.16,0,.16),values,("o","s","^"),(OCHRE,BLUE,TEAL),("Earth only","One law","Switches")):
            ax.scatter(v,y+dy,marker=m,c=c,s=95,edgecolors="white",lw=.95,zorder=3,label=tag)
        ax.set_xlim(min(-.02*values.max(),values.min()-.03*values.max()),values.max()*1.075)
        ax.grid(axis="x",color="#dce6eb",lw=.9)
        ax.tick_params(axis="x",labelsize=11,pad=6)
        if not i:
            fig.legend(loc="center",bbox_to_anchor=(.821,.795),ncol=3,frameon=False,
                       handletextpad=.2,fontsize=11,markerscale=.9,columnspacing=1.4)
    finish(fig,target,"law_races","Each point averages three training blocks and 96 starts per event. The highlighted row is the primary race set. Axes differ by body.")


def families(target):
    fig = canvas("Which athletes share a training history?",
                 "Solid lines follow the weights. A dotted connection transfers advice. Counts are motor decisions per athlete.",6.45)
    ax=fig.add_axes([.02,.105,.97,.69])
    ax.set_xlim(0,100)
    ax.set_ylim(-.6,3.55)
    ax.axis("off")
    labels = [
        ("Running", "Three blocks per body", "Same initial weights", "Earth only, one law or switches",
         "Cat switching parents", "Each continues twice", "Random or rival timing", "960,000 more per copy"),
        ("Biped hurdles", "One specialist career", "Spring", "13,893,632", "Three practice seeds", "Three rules at each seed",
         "Ordinary, random or rival", "98,304 more per copy"),
        ("Cat hurdles", "One Vault career", "Vault", "12,386,304", "Three practice seeds", "Three rules at each seed",
         "Ordinary, random or rival", "98,304 more per copy"),
        ("Cat recovery", "One constant reading", "Earlier teacher", "11,599,872", "Later student", "13,959,168",
         "PPO, Copy or PPO + KL", "Four seeds, 32,768 more")]
    for j,row in enumerate(labels):
        y=3-j
        for i,x in enumerate((.3,19.3,49.5,75.3)):
            ax.text(x,y+.08,row[2*i],weight="heavy",fontsize=12,color=(TEAL if j!=3 else OCHRE) if i==0 else INK,va="center")
            ax.text(x,y-.13,row[2*i+1],fontsize=10.3,color=NOTE,va="center")
        for x0,x1 in ((42.4,48),(68.6,74)):
            ax.annotate("",xy=(x1,y),xytext=(x0,y),arrowprops=dict(arrowstyle="-|>",color=TEAL if j<3 else OCHRE,lw=1.8))
        if j!=3:
            ax.axhline(y-.5,color=TICK,lw=.9)
    ax.plot([24,24,83],[ -.25,-.51,-.51],ls=":",lw=2.2,color=OCHRE)
    ax.annotate("",xy=(83,-.21),xytext=(83,-.54),arrowprops=dict(arrowstyle="-|>",color=OCHRE,lw=1.8))
    finish(fig,target,"inheritance","Earlier advice goes only to Copy and PPO + KL. The Biped clock study stopped at eligibility. Each study keeps its own score.")



if __name__=="__main__":
    ps=argparse.ArgumentParser(description=__doc__)
    ps.add_argument("--tables",type=Path,default=HOME/"evidence/tables")
    ps.add_argument("--out",type=Path,required=True)
    a=ps.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    recovery(a.out)
    transfer(a.tables,a.out)
    restore_cat(a.tables,a.out)
    families(a.out)
    if "biped-running" in json.loads((a.tables/"results.json").read_text()):
        laws(a.tables,a.out)
