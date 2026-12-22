"""Single-slide readout of the paired six-start changes at the original flat clock."""
from argparse import ArgumentParser
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager as fonts, pyplot as plt, patches
import numpy as np

from cues import field as f, single, testbed as t


def chart(entries,path):
    order = ("coach","plain","recent","review","late","direct","progressive")
    data = {(r["method"],int(r["seed"])):r for r in entries}
    assert len(entries)==len(data) and {(s,m) for m,s in data}==f.CELLS
    dark,white,muted,gold = "#08152c","#f6f9ff","#aabcda","#ffcc60"
    fig = plt.figure(figsize=(16,9),dpi=120,facecolor=dark)
    ax = fig.add_axes([0,0,1,1],xlim=(0,1600),ylim=(900,0))
    ax.set_axis_off()
    def text(x,y,msg,size,color=white,face="Bold",where="left"):
        font = fonts.FontProperties(fname=t.HERE.parent/"stadium/fonts"/f"Lato-{face}.ttf")
        ax.text(x,y,msg,color=color,fontsize=size,fontproperties=font,va="center",ha=where)
    text(65,54,"THE IMPOSSIBLE OLYMPICS     /     EMPTY TRACK     /     DEVELOPMENT",13,gold,"BlackItalic")
    text(63,113,"Does seeing a hurdle help the runner reach 16 m?",31,white,"BlackItalic")
    text(65,171,"Change in starts reaching 16 m when only the obstacle readings return. Same body, floor and 8 s clock.",17,muted)
    x0,y0 = 298,293
    for i,s in enumerate(t.SEEDS):
        text(x0+65*i,230,str(s),12,gold if i==0 else muted,"Black","center")
    for pos,tag in zip((1373,1482),("8 s","12 s"),strict=True):
        text(pos,220,tag,13,muted,"Black","center")
        text(pos,242,"mean",11,muted,"Bold","center")
    changes = []
    for j,m in enumerate(order):
        y = y0+j*66
        text(65,y,("Memory Coach" if m=="coach" else m.title()),17,white,"Black")
        diffs = []
        for i,s in enumerate(t.SEEDS):
            x = x0+65*i
            r = data[m,s]
            delta = [int(r["cue"+c])-int(r["flat"+c]) for c in ("8","12")]
            d = delta[0]
            assert max(map(abs,delta))<=6
            changes.append(d)
            diffs.append(delta)
            tone = "#3edcde" if d>0 else "#ff8464" if d<0 else "#253958"
            ax.add_patch(patches.FancyBboxPatch((x-30,y-28),60,56,boxstyle="round,pad=0,rounding_size=7",
                         lw=0,facecolor=tone,alpha=.3+.7*abs(d/6) if d else .65))
            text(x,y,f"{d:+}" if d else "0",16,white if abs(d)<4 else dark,"Black","center")
            if int(r["profile"]):
                ax.plot(x+19,y-18,"o",ms=6,color=gold,markeredgecolor=dark)
        for pos,d in zip((1373,1482),np.mean(diffs,axis=0),strict=True):
            text(pos,y,f"{d:+.2f}",15,white,"Black","center")
    x = np.asarray(changes)
    for a,label,color in ((65,f"{sum(x>0)} improved","#66e9e3"),(326,f"{sum(x<0)} worsened","#ff987b"),
                          (607,f"{sum(x==0)} unchanged",muted),(963,"●  Strong hurdles, weak flat test",gold)):
        text(a,770,label,17,color,"Black")
    text(65,824,"One cell per graduate. Six paired starts cover the six height orders. Zero can include failing every start both ways.",14,muted)
    text(65,862,"Gold dot requires ≥48/96 legal races, ≥12/24 marker passes and ≤6/24 flat passes. Right columns show mean change out of six.",14,muted)
    assert not path.exists()
    fig.savefig(path,facecolor=dark)
    plt.close(fig)


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("file",type=Path)
    args = p.parse_args()
    chart(single.read(f.DEST/"students.csv"),args.file)
