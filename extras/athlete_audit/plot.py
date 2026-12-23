"""Plot the named Earth and Medley outcomes plus Leap's clock intervention."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(source, out):
    with source.open() as f:
        entries=list(csv.DictReader(f))
    def lookup(name,event,clock=20,ghost="False"):
        return next(r for r in entries if (r["checkpoint"],r["event"],int(r["clock_seconds"]),
                    r["ghost_cues"],r["warning"]) == (name,event,clock,ghost,"False"))
    dark, teal, grey="#0b2539","#006e64","#a3b3bd"
    fig,axs=plt.subplots(1,3,figsize=(13.6,4.65),gridspec_kw={"width_ratios":[1,1,1.14]})
    fig.patch.set_facecolor("#f8fbfb")
    fig.text(.026,.95,"Leap runs well on Earth. The medley changes the ranking.",fontsize=19,
             fontweight="bold",color=dark)
    fig.text(.026,.887,"Frozen Biped checkpoints on 48 matched starts per comparison",
             fontsize=11,color=dark)
    fig.subplots_adjust(left=.12,right=.97,bottom=.23,top=.76,wspace=.8)

    def panel(ax,title,entries,xmax):
        labels=[label for label,_ in entries]
        x=np.array([float(row["distance_m"]) for _,row in entries])
        survivors=[int(row["survivors"]) for _,row in entries]
        ax.set_facecolor("#f8fbfb")
        ax.barh(range(len(x)),x,color=[teal if "Leap" in n else grey for n in labels],height=.57)
        ax.set_yticks(range(len(x)),labels)
        ax.set_xlim(0,xmax);ax.invert_yaxis()
        ax.set_title(title,fontsize=12,fontweight="bold",loc="left",color=dark,pad=12)
        ax.set_xlabel("Mean distance (m)",color=dark,labelpad=8)
        ax.xaxis.grid(color="#d8e4e7",alpha=.8);ax.set_axisbelow(True)
        ax.tick_params(axis="both",length=0,labelcolor=dark)
        for side in ax.spines.values():
            side.set_visible(False)
        for j,(value,alive) in enumerate(zip(x,survivors,strict=True)):
            ax.text(value+1.7,j,f"{value:.1f} m\n{alive}/48",va="center",color=dark,fontsize=8.6)
    panel(axs[0],"Earth",
          [(n,lookup(n,"earth")) for n in ("Tempo","Leap","Stride","Switch")],105)
    panel(axs[1],"Moon-to-ice",
          [(n,lookup(n,"moon_ice")) for n in ("Flux","Switch","Tempo","Leap")],105)
    panel(axs[2],"Clock input on Earth",
          [(f"Leap · {c} s",lookup("Leap","earth",c)) for c in (12,20,40)]
          + [("Leap · ghost cues",lookup("Leap","earth",20,"True"))],105)
    fig.text(.026,.064,"Labels show mean metres and survivors out of 48. Every physical race lasts 20 s. "
             "Ghost cues have no collision geometry.",fontsize=9.5,color=dark)
    with out.open("xb") as f:
        fig.savefig(f,dpi=145,format="png",facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    plot(a.source,a.out)
