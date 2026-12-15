"""Publication figures from saved tables only. Solid points are measured checkpoints."""
from pathlib import Path
import argparse
import csv
import html
import json

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
TABLES=ROOT/"generated"/"tables"
OUT=ROOT/"generated"/"figures"
OUT.mkdir(parents=True,exist_ok=True)
for face in (ROOT/"stadium"/"fonts").glob("*.ttf"):
    font_manager.fontManager.addfont(face)
INK="#102842"
LIGHT="#435d73"
GRID="#d4dfe5"
BLUE="#0374a1"
GOLD="#c4500c"
PURPLE="#8243ae"
GREEN="#08745e"
GRAY="#60798c"
CAMP={"Blitz":GOLD,"Atlas":BLUE,"Jolt":PURPLE}
SCHOOLS=[("MC","REINFORCE",GOLD),("Baseline","With baseline",BLUE),
         ("TD","One-step actor–critic",PURPLE),("PPO","PPO with GAE",GREEN)]
mpl.rcParams.update({"font.family":"Lato","font.size":14,"axes.labelsize":14,"text.color":INK,
                     "axes.labelcolor":INK,"xtick.color":LIGHT,"ytick.color":LIGHT,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.spines.left":False,"axes.edgecolor":GRID,
                     "xtick.major.size":0,"ytick.major.size":0,"xtick.major.pad":9,"ytick.major.pad":9,
                     "axes.titlelocation":"left","axes.titlepad":18,"axes.titlesize":18,
                     "axes.titleweight":"bold","legend.frameon":False,"figure.dpi":120,"savefig.dpi":120,
                     "svg.fonttype":"path","svg.hashsalt":"Olympics"})
catalog=[]


def read(name):
    def cast(v):
        try:
            return float(v)
        except ValueError:
            return v
    with (TABLES/(name+".csv")).open() as f:
        return [{k:v if k in ('track','script','order') else cast(v) for k,v in row.items()} for row in csv.DictReader(f)]


def sel(data,**where):
    return [r for r in data if all(r[k]==v for k,v in where.items())]


def new(title,sub,section,col=1,ratios=None,left=.078,wspace=.24):
    fig,ax=plt.subplots(1,col,figsize=(16,9),gridspec_kw={"width_ratios":ratios})
    fig.subplots_adjust(left=left,right=.956,top=.705,bottom=.206,wspace=wspace)
    fig.text(.048,.936,"THE IMPOSSIBLE OLYMPICS      /      "+section.upper(),
             weight=900,size=13.5,color=BLUE)
    fig.text(.046,.848,title,size=30,weight=900)
    fig.text(.048,.790,sub,size=16.2,color=LIGHT)
    for a in np.atleast_1d(ax):
        a.set_axisbelow(True)
        a.grid(True,axis="y",color=GRID,lw=.85)
    return fig,ax


def finish(fig,key,detail,sources,legend=None):
    if legend:
        fig.legend(handles=legend,loc="lower center",bbox_to_anchor=(.5,.082),ncols=len(legend),fontsize=13.5)
    fig.text(.048,.045,detail,color=LIGHT,size=13.4)
    fig.canvas.draw()
    bounds=fig.get_window_extent()
    renderer=fig.canvas.get_renderer()
    # Matplotlib also creates artists for ticks just outside each axis.
    # They exist in the object graph but the renderer skips them.
    outside={label for ax in fig.axes for axis in (ax.xaxis,ax.yaxis)
        for pos,tick in zip(axis.get_majorticklocs(),axis.get_major_ticks())
        if not min(axis.get_view_interval())-1e-6<=pos<=max(axis.get_view_interval())+1e-6
        for label in (tick.label1,tick.label2)}
    for obj in fig.findobj(mpl.text.Text):
        if obj in outside:
            continue
        if obj.get_visible() and obj.get_text():
            box=obj.get_window_extent(renderer)
            if box.width and (box.x0<-1 or box.y0<-1 or box.x1>bounds.x1+1 or box.y1>bounds.y1+1):
                raise ValueError((key,obj.get_text(),box))
    fig.savefig(OUT/(key+".png"),facecolor="white")
    fig.savefig(OUT/(key+".svg"),facecolor="white",metadata={"Date":None})
    catalog.append(dict(key=key,title=fig.texts[1].get_text(),note=detail,files=sources.split()))
    plt.close(fig)
    print("figure",key,flush=True)


def line(ax,x,y,color,label,marker="o",size=7):
    return ax.plot(x,y,color=color,lw=3.3,marker=marker,ms=size,mew=1.4,mec="white",
                   clip_on=False,label=label)[0]


def curves():
    trial=read("validation_curve_seed")
    f,axes=new("Training speed and consistency vary by camp",
        "Each thin line follows one of eight seeds on the tuning starts. Bold lines are means at the recorded checkpoints.",
        "Training progress",3,wspace=.15)
    for i,(ax,(name,c)) in enumerate(zip(axes,CAMP.items())):
        data=sel(trial,camp=name)
        t=sorted({r["round"] for r in data})
        all_y=[]
        for s in sorted({r["seed"] for r in data}):
            y=[sel(data,seed=s,round=r)[0]["score"] for r in t]
            ax.plot(t,y,color=c,alpha=.34,lw=1.6)
            all_y.append(y)
        mean=np.mean(all_y,axis=0)
        line(ax,t,mean,c,name)
        ax.set_title(f"{name}    {mean[-1]:.1f} m at round 1,024",color=c)
        ax.set(xticks=[0,256,512,768,1024],xlabel="Training round",xlim=(-22,1050),ylim=(-6,76))
        if i==0:
            ax.set_ylabel("Balanced distance score (m)")
        else:
            ax.set_yticklabels([])
        assert np.max(all_y)<76 and np.min(all_y)>-6
    finish(f,"training","Each round contains 1,536 new decisions. The score gives half the weight to fixed races and half to changing races.",
           "validation_curve_seed validation_curve")


def algorithms():
    data=read("algorithm_seed")
    fig,(a,b)=new("Which learner got the most out of 786,432 decisions?",
        "All four use the same six continuous motors. Each point on the learning curve averages five independent training seeds.",
        "Algorithm comparison",2,[1.42,1],wspace=.21)
    a.set_title("Balanced distance score (m)")
    b.set_title("All five scores at round 512 (m)")
    handles=[]
    for j,(method,name,c) in enumerate(SCHOOLS):
        runs=sel(data,method=method)
        x=sorted({r["round"] for r in runs})
        y=[np.mean([r["score"] for r in sel(runs,round=t)]) for t in x]
        handles.append(line(a,x,y,c,name,"os^D"[j]))
        vals=[v["score"] for v in sorted(sel(runs,round=512),key=lambda v:v["seed"])]
        b.scatter(j+np.linspace(-.19,.19,len(vals)),vals,s=67,marker="os^D"[j],color=c,zorder=4)
        b.plot([j-.31,j+.31],[y[-1]]*2,color=INK,lw=2.1,zorder=3)
        b.text(j,max(vals)+2.4,f"{y[-1]:.2f}",color=c,weight=900,size=15.2,ha='center')
    a.set(xlim=(-7,520),xticks=[0,64,128,256,384,512],xlabel="Training round",ylim=(-6,53))
    b.set(xlim=(-.5,3.5),xticks=range(4),xticklabels=["MC","Baseline","TD","PPO"],ylim=(-6,53))
    for ax in (a,b):
        ax.axhline(0,color=LIGHT,lw=1)
    finish(fig,"algorithms","Bars mark the means. Each PPO round used 120 optimizer steps. Each other original recipe used one.",
           "algorithm_summary algorithm_seed algorithm_spread",handles)


def setup_axis(a,labels):
    a.grid(False,axis="y")
    a.grid(True,axis="x",color=GRID,lw=.85)
    a.axvline(0,color=INK,lw=1.4,zorder=1)
    a.set(yticks=np.arange(len(labels)),yticklabels=labels,ylim=(len(labels)-.48,-.66))
    a.spines["bottom"].set_visible(False)
    a.xaxis.set_major_locator(MaxNLocator(6))


def bars(ax,y,data,key):
    for pos,rec in enumerate(data):
        z=rec[key]
        c=BLUE if z<0 else PURPLE
        ax.plot([0,z],[pos,pos],lw=3.2,color=c,zorder=2)
        ax.scatter(z,pos,color=c,s=48,zorder=3)
        ax.annotate(f"{z:+.2f}",(z,pos),xytext=(9 if z>=0 else -9,0),textcoords="offset points",
                    ha="left" if z>=0 else "right",va="center",size=12.7,weight="bold",color=c)
    setup_axis(ax,y)
    ax.set_xlabel("Jolt minus Atlas (m)",labelpad=10)


def pairs():
    data=read("paired")
    fig,(a,b)=new("A faster runner and a better response are different things",
        "Every row compares two agents trained from the same initialization. Positive values favor Jolt. The horizontal scales differ.",
        "Eight independent pairs",2,wspace=.21,left=.09)
    a.set_title("Surprise race gap, mean "+f"{np.mean([r['P'] for r in data]):+.2f} m".replace("-","−"))
    b.set_title("Effect of switching, mean "+f"{np.mean([r['T'] for r in data]):+.2f} m".replace("-","−"))
    names=[str(int(r["seed"])) for r in data]
    bars(a,names,data,"P")
    bars(b,names,data,"T")
    a.set_xlim(-24,28)
    b.set_xlim(-1.8,6.4)
    a.set_ylabel("Training seed")
    finish(fig,"gaps","Each row averages 16 starts and three events. The right plot compares both directions with fixed worlds.",
           "paired contrasts sensitivity")


def events():
    data=sel(read("seed_event"),cut="finish")
    fig,axes=new("Rear drive stood out in the first eight pairs",
        "Each dot is one training pair. Every estimate compares complementary changes with equal exposure to fixed worlds.",
        "Event differences",2,wspace=.32,left=.14)
    labels=["Moon","Butter","Sleepy","All three"]
    for i,(ax,key,title) in enumerate(zip(axes,["T","C"],["Total change in relative distance","Controller contribution at identical states"])):
        ax.set_title(title)
        setup_axis(ax,labels)
        ax.set_xlabel("Jolt advantage (m)",labelpad=10)
        for j,event in enumerate(["Moon","Butter","Sleepy","All"]):
            v=np.array([r[key] for r in sel(data,event=event)])
            ax.scatter(v,j+np.linspace(-.21,.21,len(v)),s=65,color=PURPLE if i==0 else GREEN,alpha=.86)
            ax.scatter(v.mean(),j,marker="D",color=INK,edgecolor="white",lw=1.3,s=117,zorder=4)
            ax.text(1.01,j,f"{np.mean(v):+.2f}",transform=ax.get_yaxis_transform(),
                    ha="left",va="center",weight=900,fontsize=13)
    low=min(min(r[k] for r in data) for k in ["T","C"])
    hi=max(max(r[k] for r in data) for k in ["T","C"])
    for a in axes:
        a.set_xlim(np.floor(low)-.5,np.ceil(hi)+.6)
    finish(fig,"events","Diamonds mark the means. The event with the strongest signal was chosen for a separate test using 16 fresh training pairs.",
           "seed_event contrasts directions_seed")


def recovery():
    data=read("contrasts")
    times=["initial","end_change","post","finish"]
    keys=["C","S","T"]
    fig,axes=new("Where did the disturbance advantage come from?",
        "Values at each cut subtract the corresponding unchanged branch. Each event averages both directions over the eight training pairs.",
        "Controller swaps",3,wspace=.17)
    for j,(a,event,title) in enumerate(zip(axes,["Moon","Butter","Sleepy"],["Moon Bounce","Butter Track","Sleepy Leg"])):
        a.set_title(title)
        a.axhline(0,lw=1.3,color=LIGHT)
        val=lambda k,cut:sel(data,cut=cut,event=event,metric=k)[0]["mean"]
        handles=[]
        for k,c,n,marker in zip(keys,[GREEN,GOLD,PURPLE],["Controller","State","Total"],"osD"):
            vals=[val(k,cut) for cut in times]
            handles.append(line(a,range(4),vals,c,n,marker))
        a.set(xticks=range(4),xticklabels=["Onset\n+ 2 s","Restore","Restore\n+ 2 s","Finish"],xlim=(-.18,3.20))
        a.tick_params(axis='x',labelsize=12.8)
        if j==0:
            a.set_ylabel("Change in distance gap (m)")
        else:
            a.set_yticklabels([])
    relevant=[r["mean"] for r in data if r["metric"] in keys and r["cut"] in times]
    for a in axes:
        a.set_ylim(min(relevant)-.25,max(relevant)+.25)
    finish(fig,"recovery","Equal spacing marks event order. Recovery is the change from restoration to two seconds later. The total is the sum of controller and state.",
           "directions contrasts",handles)


def baseline():
    data=read("variance_seed")
    fig,(a,b)=new("A more stable gradient did not guarantee a longer run",
        "The left comparison uses the same frozen actor on matched batches. The right compares two separately trained policies per seed.",
        "Monte Carlo estimates",2,wspace=.22)
    a.set_title("Gradient variance with baseline / without")
    a.axhline(1,color=LIGHT,lw=1.5,ls='--')
    t=[0,128,512]
    y=[]
    for seed in sorted({r["seed"] for r in data}):
        v=[sel(data,seed=seed,round=i)[0]["ratio"] for i in t]
        a.plot(t,v,color=BLUE,lw=1.6,alpha=.47,marker="o")
        y.append(v)
    line(a,t,np.mean(y,axis=0),BLUE,"Mean","D",9)
    a.set(xticks=t,xlabel="Training round",ylim=(0,1.22))
    b.set_title("Distance score per training seed (m)")
    final=sel(read("algorithm_seed"),round=512)
    y=[]
    for seed in sorted({r["seed"] for r in final}):
        v=[sel(final,seed=seed,method=m)[0]["score"] for m in ("MC","Baseline")]
        b.plot([0,1],v,color=GRAY,alpha=.76,marker="o",lw=2)
        y.append(v)
    means=np.mean(y,axis=0)
    line(b,[0,1],means,PURPLE,"Mean","D",10)
    for j,z in enumerate(means):
        b.annotate(f"{z:.2f}",(j,z),xytext=(11 if j else -11,0),textcoords="offset points",
                   ha="left" if j else "right",va="center",color=PURPLE,weight=900)
    b.set(xticks=[0,1],xticklabels=["REINFORCE","With baseline"],xlim=(-.24,1.24),ylim=(-5.4,21.5))
    b.axhline(0,lw=1,color=LIGHT)
    finish(fig,"baseline","Thin lines follow the five seeds. Diamonds show arithmetic means. Each variance estimate uses 32 independent six-episode batches.",
           "variance_seed algorithm_seed")



def components():
    data=read("components_seed")
    learners=read("algorithm_seed")
    frequent=read("cadence_seed")
    fig,(a,b)=new("Which changes helped the PPO recipe?",
        "All arms get 512 rounds. Each point represents one training seed. Numbers and diamonds mark the five-seed means.",
        "Data reuse and credit",2,left=.18,wspace=.47)
    fig.subplots_adjust(right=.914,wspace=.52)
    names=["Reference PPO","One pass","One-step credit","Full return","Wider clip"]
    make=lambda v:[r["score"] for r in v]
    for j,(ax,series,labels,title) in enumerate([
        (a,[make(sel(data,variant=k)) for k in ("reference","one_pass","td","returns","wide")],names,"One change to PPO"),
        (b,[make(sel(learners,method="TD",round=512)),make(frequent),make(sel(learners,method="PPO",round=512))],
         ["Batch TD","Frequent TD","PPO"],"Optimizer frequency")]):
        ax.set_title(title)
        setup_axis(ax,labels)
        for i,nums in enumerate(series):
            assert len(nums)==5
            c=GREEN if labels[i].endswith("PPO") else BLUE
            ax.scatter(nums,i+np.linspace(-.18,.18,5),s=66,color=c)
            ax.scatter(np.mean(nums),i,s=126,marker="D",color=INK,edgecolor="white",lw=1.3,zorder=4)
            ax.text(1.03,i,f"{np.mean(nums):.2f}",transform=ax.get_yaxis_transform(),
                    ha="left",va="center",weight="bold")
        ax.set_xlabel("Balanced distance score (m)",labelpad=8)
    low=min(a.get_xlim()[0],b.get_xlim()[0])
    high=max(a.get_xlim()[1],b.get_xlim()[1])
    for ax in (a,b):
        ax.set_xlim(low-1,high+1)
    finish(fig,"components","Optimizer steps per round range from one for batch TD to 128 for frequent TD. Reference PPO takes 120.",
           "components_seed cadence_seed algorithm_seed")


def noise():
    data=read("noise_seed")
    fig,(a,b)=new("How much motor noise helped the runners learn?",
        "We varied the initial Gaussian spread. Thin lines follow individual training seeds. Thick lines show averages.",
        "Exploration and exploitation",2,wspace=.23)
    scales=sorted({r["log_std"] for r in data})
    x=np.arange(3)
    handles=[]
    for ax,k,c,title,mark in [(a,"deterministic",PURPLE,"Mean actions","o"),(a,"sampled",BLUE,"Sampled actions","s"),
                              (b,"sat_early",GOLD,"First 32 rounds","^"),(b,"sat_late",GREEN,"Last 32 rounds","D")]:
        traces=[]
        for seed in sorted({r["seed"] for r in data}):
            series=[sel(data,seed=seed,log_std=t)[0][k]*(100 if ax is b else 1) for t in scales]
            traces.append(series)
            ax.plot(x,series,color=c,lw=1.5,alpha=.32)
        handles.append(line(ax,x,np.mean(traces,axis=0),c,title,mark))
    for ax in (a,b):
        ax.set(xticks=x,xticklabels=[f"{np.exp(t):.3f}" for t in scales],xlabel="Initial standard deviation")
        ax.set_xlim(-.10,2.10)
    a.set_title("Distance at round 512 (m)")
    b.set_title("Motor commands outside [−1, 1] (%)")
    b.set_ylim(bottom=0)
    finish(fig,"noise","Each condition includes five seeds. Each sampled race uses a common noise sequence for the same starting state and event.",
           "noise_seed noise",handles)


def replication():
    first=sel(read("seed_event"),event="Sleepy",cut="finish")
    second=read("repeat_motor")
    fig,(a,b)=new("Does the rear-drive effect repeat on new pairs?",
        "The first group motivated the second. Each point shows the average over all starts for a single matched training pair.",
        "Independent replication",2,left=.15,wspace=.24)
    fig.subplots_adjust(right=.91)
    names=["Both directions","Loss of power","Power returns"]
    for ax,rows,title in [(a,first,"First eight pairs"),(b,second,"Sixteen new pairs")]:
        ax.set_title(title)
        setup_axis(ax,names)
        if ax is b:
            ax.tick_params(axis="y",labelleft=False)
        for j,(c,key) in enumerate(zip([PURPLE,GOLD,GREEN],("T","TE","TX"))):
            z=np.array([t[key] for t in rows])
            y=np.linspace(-.23,.23,len(rows))
            ax.scatter(z,j+y,s=54,color=c,alpha=.84)
            ax.scatter(z.mean(),j,marker="D",color=INK,edgecolor="white",lw=1.5,s=143,zorder=3)
            ax.text(1.01,j,f"{z.mean():+.2f}",transform=ax.get_yaxis_transform(),
                    ha="left",va="center",size=13.2,weight=900)
        ax.set_xlabel("Change in Jolt’s relative distance (m)",labelpad=10)
    low=min(a.get_xlim()[0],b.get_xlim()[0])
    high=max(a.get_xlim()[1],b.get_xlim()[1])
    for ax in (a,b):
        ax.set_xlim(low,high)
    finish(fig,"replication","Diamonds show means. The replication rule required at least 12 positive pairs and a mean of at least 1 m for both directions together.",
           "repeat_motor repeat_estimates seed_event")


def bank_check():
    check,=sel(read("bank_check"),event="Sleepy",metric="T")
    rows=sel(read("bank_pairs"),event="Sleepy",cut="finish")
    panels=["study","replication"]
    fig,axes=new("Did the rear-drive result follow the runners or the starts?",
        "Each line joins the same trained pair on two sets of starts. Diamonds mark group means. Positive values favour switching practice.",
        "Rear drive   /   Follow-up on reused starts",2,left=.09,wspace=.19)
    for j,(ax,cohort,count,hue) in enumerate(zip(axes,panels,[8,16],[BLUE,PURPLE])):
        pairs=sel(rows,cohort=cohort)
        seeds=sorted({r["seed"] for r in pairs})
        assert len(seeds)==count and len(pairs)==2*count
        ax.axhline(0,color=INK,lw=1.4,ls=(0,(4,3)))
        ax.set_title(("Original" if not j else "Replication")+f" cohort   /   {count} training pairs")
        ax.set_xticks([0,1],["First 16 starts","Later 32 starts"])
        ax.set_xlim(-.23,1.23)
        ax.set_ylabel("Switching contrast T (m)",labelpad=8)
        pts=np.array([[sel(pairs,seed=s,panel=p)[0]["T"] for p in panels] for s in seeds])
        for line_y in pts:
            ax.plot([0,1],line_y,lw=1.75,alpha=.60,marker="o",ms=5.5,color=hue)
        means=pts.mean(axis=0)
        assert np.allclose(means,[check[k] for k in (("old_old","old_new"),("new_old","new_new"))[j]])
        ax.plot([0,1],means,color=INK,lw=3,marker="D",ms=11,mec="white",mew=1.4,zorder=3)
        for x,v in enumerate(means):
            ax.text(x+(1 if x else -1)*.05,v,f"{v:+.2f}",color=INK,size=14,weight=900,
                    ha="left" if x else "right",va="center",
                    bbox=dict(boxstyle="round,pad=.16",fc="white",ec="none"))
    low=min(ax.get_ylim()[0] for ax in axes)
    high=max(ax.get_ylim()[1] for ax in axes)
    for ax in axes:
        ax.set_ylim(low,high)
    detail=(f"The two study means differ by {check['total']:+.2f} m. Averaging both substitution orders assigns "
            f"{check['cohort']:+.2f} m to the trained pairs and {check['starts']:+.2f} m to starts and timing.")
    finish(fig,"cohorts",detail,"bank_pairs bank_cells bank_check")


def walkers():
    results=read("walker_test")
    show=next(r for r in results if r["classroom"]==1)
    chosen=[sel(results,name=k)[0] for k in ("upright","shared","noise1","noise2","alternating")]+[show]
    fig,(a,b)=new("Finishing and alternating are separate achievements",
        "Each walker raced the same 100 new starts. The final walker was chosen on earlier starts before opening this test.",
        "Twenty-second walker",2,left=.16,wspace=.36)
    labels=["Upright bonus 3","Shared actor","Partner 1×","Partner 2×","Early gait","Selected gait"]
    for ax,title in ((a,"Outcomes per 100 starts"),(b,"Supported lead changes per race")):
        ax.set_title(title)
        ax.grid(False,axis="y")
        ax.grid(True,axis="x",color=GRID,lw=.9)
        ax.set(yticks=range(len(labels)),yticklabels=labels,ylim=(len(labels)-.5,-.6))
        ax.spines["bottom"].set_visible(False)
    pos=np.arange(len(labels))
    finishes=np.array([100*r["finish"] for r in chosen])
    goals=np.array([100*r["goal"] for r in chosen])
    h=a.barh(pos-.146,finishes,height=.26,color=BLUE,label="Finish")
    j=a.barh(pos+.146,goals,height=.26,color=PURPLE,label="Full goal")
    a.bar_label(h,fmt="%.0f",padding=5,size=12)
    a.bar_label(j,fmt="%.0f",padding=5,size=12)
    a.set(xticks=[0,25,50,75,100],xlim=(0,116))
    counts=[r["median_changes"] for r in chosen]
    bars2=b.barh(pos,counts,height=.47,color=GREEN,label="Median changes")
    b.bar_label(bars2,fmt="%g",padding=5,size=13)
    b.set_xlim(0,max(26,max(counts)*1.19))
    b.axvline(20,color=INK,ls="--",lw=1.5)
    finish(fig,"walker","The full goal requires 20 seconds upright, 50 metres, 20 supported changes and four in the final five seconds. Falls remain in all summaries.",
           "walker_test",[h,j,bars2])


def long_race():
    data=read("endurance_tune")
    performance=read("endurance_overall")
    rows=sorted({int(r["epoch"]) for r in data})
    fig,(a,b)=new("What did longer practice buy the Live roster?",
        "The Live runners learned with a 20-second clock. The additional training also reduces the optimizer step size.",
        "Live exhibition",2,[1.19,1],wspace=.22)
    a.set_title("Five-event tuning average (m)")
    b.set_title("Five events on fresh Live starts (m)")
    handles=[]
    final=sorted(set(t["epoch"] for t in performance))
    for i,(name,c) in enumerate(CAMP.items()):
        y=[np.mean([r["metres"] for r in sel(data,camp=name,epoch=q)]) for q in rows]
        handles.append(line(a,rows,y,c,name,"osD"[i]))
        vals=[sel(performance,camp=name,epoch=k)[0]["metres"] for k in final]
        handles2=b.bar(np.arange(len(final))+(i-1)*.258,vals,width=.24,color=c)
        b.bar_label(handles2,fmt="%.1f",padding=5,fontsize=11.5)
    b.set_ylim(0,b.get_ylim()[1]*1.15)
    for axis,ticks in ((a,rows),(b,final)):
        axis.set_xticks(ticks if axis is a else np.arange(len(ticks)),[str(int(v)) for v in ticks],fontsize=12)
        axis.set_xlabel("Training round",labelpad=8)
    finish(fig,"live","Each point averages three training seeds. The left uses eight tuning starts, the right twenty fresh starts. Live uses different physics.",
           "endurance_tune endurance_overall",handles)



def stride():
    data=read("stride")
    key=int(data[0]['key'])
    fig,(a,b)=new("Which foot actually carries the runner?",
       f"A single filmed race on start {key}. Load is measured in multiples of body weight. A blank in the left plot means no qualifying lead.",
       "Foot contact",2,[1.29,1],left=.152,wspace=.21)
    titles=["Upright bonus 3","Early gait","Selected gait"]
    colors={-1:BLUE,1:GOLD}
    a.grid(axis="y",visible=False)
    a.grid(axis="x",visible=True,color=GRID)
    a.set_title("Loaded lead foot over the whole race")
    b.set_title("Foot load in the first 3 seconds")
    a.set(xlim=(0,20),ylim=(2.44,-.44),yticks=[0,1,2],yticklabels=titles)
    a.set_xticks([0,5,10,15,20])
    a.set_xlabel("Race time (s)",labelpad=9)
    b.axis("off")
    box=b.get_position()
    max_load=1
    lines=[]
    for i in range(3):
        vals=sel(data,lane=i)
        times=np.array([r["seconds"] for r in vals])
        foot=np.array([r["support"] for r in vals])
        assert all(r["key"]==key for r in vals)
        for leg in (-1,1):
            chosen=times[foot==leg]
            a.vlines(chosen,i+leg*.15-.14,i+leg*.15+.14,lw=1,color=colors[leg])
        if len(vals)<2500:
            a.hlines(i,times[-1],20,color=GRID,lw=1.9,ls=':')
            a.scatter([times[-1]],[i],marker="x",color=INK,s=75,zorder=9)
        ax=fig.add_axes([box.x0,box.y0+(2-i)*box.height*.346,box.width,box.height*.31])
        lines.append(ax)
        ax.grid(axis='y',color=GRID)
        ax.set_axisbelow(True)
        if i<2:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("Race time (s)",labelpad=9)
        ax.set_xticks([0,1,2,3])
        ax.set_xlim(0,3)
        for leg,mode,lab in ((-1,'left_bw','Left'),(1,'right_bw','Right')):
            loads=[r[mode] for r in vals if r["seconds"]<=3]
            max_load=max(max_load,max(loads))
            ax.plot(times[:len(loads)],loads,color=colors[leg],lw=1.6,label=lab)
    for ax in lines:
        ax.set_ylim(-.15,max_load*1.12)
        ax.set_yticks([0,int(max_load*.85)])
    finish(fig,"stride","The leader is at least 10 cm ahead and carries at least 10% of body weight while the other foot carries less. A cross marks a fall.",
           "stride",lines[0].get_legend_handles_labels()[0])


def survival():
    scores=read("reliability")
    raw=read("survival")
    fig,(a,b)=new("What makes a finish convincing?",
        "One frozen biped. The left panel reuses 100 starting directions. The right tests the gait rule on 500 standard starts.",
        "Gait reliability",2,wspace=.22)
    a.set_title("Upright during the race (%)")
    handles=[]
    lower=100
    for g,color,fmt in [(1,BLUE,'-'),(2,GOLD,'--'),(4,PURPLE,'-.')]:
        pts=sel(raw,n=100,gain=g)
        lower=min(lower,pts[-1]['standing'])
        handles.append(a.step([v['seconds'] for v in pts],[v['standing'] for v in pts],where='post',
                          c=color,lw=3,ls=fmt,label=f'{g}× reset noise')[0])
    # The two late falls are one percentage point apart from the full panel.
    low=max(0,lower-1)
    a.set(xticks=[0,5,10,15,20],xlim=(0,20),ylim=(low,100+max(.25,(100-low)*.11)))
    a.set_yticks(np.arange(low,101,max(1,int((100-low)/5))))
    a.set_xlabel("Elapsed time (s)",labelpad=9)
    b.set_title("All four gait requirements met (out of 500)")
    r=sel(scores,n=500,gain=1)[0]
    vals=[r['goal1'],r['goal4'],r['goal8']]
    bars=b.bar(np.arange(3),vals,width=.57,color=GREEN)
    b.bar_label(bars,fmt='%g',padding=5,fontsize=14)
    b.set_ylim(0,550)
    b.set_xticks(np.arange(3),['1 sample','4 samples','8 samples'])
    b.set_xlabel("Consecutive samples required per support",labelpad=9)
    finish(fig,"survival","The 100 paired starts form part of the 500. Both experiments are separate from the original 100-start test. One decision takes 8 ms.",
        "survival reliability",handles)


def lengths():
    data=read("lengths")
    rows=sorted({int(r["seconds"]) for r in data})
    assert rows==[20,40,60,80,100] and len(data)==20 and all(r["n"]==20 for r in data)
    fig,(a,b)=new("How far can we stretch a 20-second race?",
       "The deadline changes the clock input throughout each run. All four athletes use frozen policies, with no resets after a fall.",
       "Live exhibition",2,[1,1],wspace=.22)
    a.set_title("Walker still upright (out of 20 starts)")
    b.set_title("Mean speed on flat Earth (m/s)")
    handles=[]
    for i,(var,color,lab) in enumerate([("through_20s",GRAY,"At 20 s"),("finish",GREEN,"At the horn")]):
        vals=[int(sel(data,name="Biped",seconds=s)[0][var]) for s in rows]
        bars=a.bar(np.arange(5)+(i-.5)*.34,vals,.32,color=color,label=lab)
        a.bar_label(bars,padding=6,fontsize=12)
        handles.append(bars)
    a.set_ylim(0,22)
    a.set_yticks([0,5,10,15,20])
    a.set_xticks(np.arange(5),rows)
    for i,(camp,color) in enumerate(CAMP.items()):
        speeds=[sel(data,name=camp,seconds=s)[0]["metres"]/s for s in rows]
        handles.append(line(b,rows,speeds,color,camp,"osD"[i]))
    b.set_xticks(rows)
    for ax in [a,b]:
        ax.set_xlabel("Race length (s)",labelpad=8)
    finish(fig,"lengths","Each duration uses the same 20 starts within each body. The three cat policies can keep scoring even if they turn upside down.",
       "lengths",handles)


def influence():
    pairs=sel(read("seed_event"),cut="finish")
    atlas=sel(read("posture_seed"),team="Atlas",race="surprise")
    case=max(atlas,key=lambda r:r["inverted"])["seed"]
    assert case==40091
    fig,(a,b)=new("One acrobatic policy changes the ice result",
        "The original estimate includes every pair. Removing one at a time asks how much each pair influenced the mean.",
        "Sensitivity to the training seed",2,left=.116,wspace=.36)
    a.set_title("Atlas, average seconds inverted")
    x=np.array([r["inverted"] for r in atlas])
    positions=np.arange(len(x))
    cols=[GOLD if v["seed"]==case else BLUE for v in atlas]
    h=a.barh(positions,x,height=.48,color=cols)
    a.bar_label(h,fmt="%.2f",padding=5,size=12.8)
    setup_axis(a,[str(int(r['seed'])) for r in atlas])
    a.set_xlim(0,12.8)
    a.set_xticks([0,3.2,6.4,9.6,12.8])
    a.set_xlabel("Time during Earth-start surprises (s)",labelpad=8)
    b.set_title("Change in the gap from switching")
    setup_axis(b,["Moon","Butter","Sleepy","All three"])
    for i,k in enumerate(("Moon","Butter","Sleepy","All")):
        z=sel(pairs,event=k)
        y=np.arange(8)*.061-.22+i
        left=np.array([np.mean([r['T'] for r in z if r['seed']!=p['seed']]) for p in z])
        index=next(j for j,r in enumerate(z) if r['seed']==case)
        other=np.arange(8)!=index
        ordinary=b.scatter(left[other],y[other],s=53,color=BLUE,label="Other omissions",alpha=.8)
        removed=b.scatter(left[index],y[index],s=90,color=GOLD,label="Without 40091",marker="s")
        complete=b.scatter(np.mean([r['T'] for r in z]),i,s=135,marker="D",color=INK,edgecolors="white",lw=1.2,
                           zorder=4,label="Full sample")
        if k=="All":
            assert abs(left[index]-sel(read("sensitivity"),omitted=case)[0]["T"])<1e-10
        if k=="Butter":
            assert np.isclose(left[index],-.72,atol=.005)
    b.set(xlim=(-1.25,3.34),xticks=[-1,0,1,2,3])
    b.set_xlabel("Change in Jolt’s relative distance (m)",labelpad=8)
    finish(fig,"influence","Removing pair 40091 changes the Butter estimate from +0.64 m to −0.72 m. This is a sensitivity check after seeing the results.",
           "seed_event posture_seed sensitivity",[complete,ordinary,removed])


def checkpoint_choice():
    x=sel(read("walker_scale"),name="scale/63022_1_1")
    assert len(x)==24 and all(r["n"]==5 for r in x)
    fig,(a,b)=new("The last checkpoint can miss the best stride",
        "One whole-body walker, five screening starts. Each point adds 64 PPO rounds. This curve motivated a separate validation.",
        "Biped development",2,wspace=.20)
    steps=np.array([p['round'] for p in x],dtype=int)
    np.testing.assert_array_equal(steps,np.arange(64,1537,64))
    handles=[]
    for ax in [a,b]:
        ax.axvline(1024,lw=1.55,ls="--",color=GRAY)
        ax.set_xlim(20,1570)
        ax.set_xticks([64,256,512,768,1024,1280,1536])
        ax.tick_params(axis='x',labelsize=12)
        ax.set_xlabel("Training round",labelpad=9)
    for ax,k,txt,color,style in [(a,'finish','Finish',BLUE,'o'),(a,'goal','Full goal',PURPLE,'s'),
                                (b,'metres','Distance',GREEN,'D')]:
        y=[p[k]*(5 if ax is a else 1) for p in x]
        handles.append(line(ax,steps,y,color,txt,style,6))
    a.set_title("Successes in five attempts")
    b.set_title("Average distance including falls (m)")
    a.set(ylim=(-.28,5.26),yticks=np.arange(6))
    b.set_ylim(bottom=0)
    finish(fig,"checkpoint","Seed 63022, scaled inputs, rate 0.0001. The walker passed all five gait checks at round 1,024 and fell in every race at round 1,536.",
           "walker_scale",handles)


def walker_selection():
    data=sel(read("selection"),tested=1)
    assert len(data)==9 and sum(r["chosen"] for r in data)==1
    data.sort(key=lambda d:(-d["confirm_goal"],-d["confirm_finish"],d["name"]))
    names=dict(scale="Input scaling",step="Step reward",stability="Reduced rate",windows="Rollout length",upright3="Upright bonus 3")
    labels=[("Repeat "+str(int(r["seed"])) if r["family"]=="repeat" else names[r["family"]]) for r in data]
    fig,(a,b)=new("We chose the walker before opening the final test",
        "Each row follows one frozen checkpoint. Success requires a finish, distance, alternating supports and a late change of lead.",
        "Biped selection",2,left=.167,wspace=.115)
    k=[int(r["chosen"]) for r in data].index(1)
    assert k==0
    handles=[]
    for col,(ax,field,txt) in enumerate([(a,"confirm","Confirmation starts"),(b,"test","New test starts")]):
        ax.set_title(txt+" (out of 100)")
        ax.set(yticks=np.arange(len(labels)),yticklabels=labels if col==0 else [""]*len(labels),ylim=(len(labels)-.48,-.64),
               xlim=(-2,111),xticks=np.arange(0,101,25))
        ax.grid(axis="y",visible=False)
        ax.grid(True,axis="x",color=GRID)
        ax.spines['bottom'].set_visible(False)
        values=[r[field+'_goal'] for r in data]
        bars=ax.barh(np.arange(len(labels)),values,height=.56,color=[PURPLE if i==k else BLUE for i in range(len(labels))])
        ax.bar_label(bars,fmt='%g',padding=4,size=12)
        if col==0:
            ax.get_yticklabels()[k].set_color(PURPLE)
            ax.get_yticklabels()[k].set_weight('bold')
            handles=[bars[0],bars[1]]
            handles[0].set_label('Selected before test')
            handles[1].set_label('Other family representatives and repeats')
    finish(fig,"selection","Rows are ordered by confirmation score. The first two policies share a parent. Small changes in rank can come from a different set of starts.",
        "selection",handles)


def new_rewards():
    rows=sel(read("credit_seed"),group="overall")
    fig,(a,b)=new("Which reward values an upright runner?",
        "Each point is one of eight fresh Atlas training seeds. Diamonds mark averages. The original competition still pays for all signed travel.",
        "Reward design",2,left=.15,wspace=.31)
    for ax in [a,b]:
        ax.set_xticks([0,1,2],['Distance','Effort cost','Upright credit'])
        ax.tick_params(axis='x',labelsize=13)
        ax.set_xlim(-.23,2.23)
        ax.set_xlabel("Training reward",labelpad=12)
    a.set_title("Distance with upright credit (m)")
    b.set_title("Seconds inverted in 12.8 s")
    for j,(ax,k) in enumerate([(a,'score'),(b,'inverted')]):
        vals=[]
        for s in sorted(set(r['seed'] for r in rows)):
            y=[sel(rows,seed=s,objective=o)[0][k] for o in ['distance','effort','upright']]
            vals.append(y)
            ax.plot([0,1,2],y,color=BLUE if j==0 else GOLD,lw=1.75,marker="o",alpha=.58)
        assert len(vals)==8
        avg=np.mean(vals,axis=0)
        ax.scatter([0,1,2],avg,color=INK,s=130,marker="D",zorder=4,edgecolors="white",lw=1.4)
        ax.set_ylim(bottom=min(0,np.min(vals)),top=max(1,np.max(vals)*1.10))
    finish(fig,"reward","The upright rule cancels positive travel on inverted decisions and keeps every loss. Each seed has equal weight on fixed and changing tracks.",
           "credit_seed credit_spread credit_tracks credit_case")


def walker_forks():
    rows=read("walker_forks")
    assert len(rows)==8 and all(int(r["seed"])==63801+i for i,r in enumerate(rows))
    fig,axes=new("Can a new training run reproduce the selected gait?",
        "Each parent trained for 1,024 rounds. Two continuations share that exact parent and receive a further 480 rounds.",
        "Twenty-second walker",2,wspace=.18)
    x=np.arange(8)
    for ax,metric,caption in zip(axes,("finish","goal"),("Finished upright","Met all four gait requirements")):
        ax.set_title(caption+" (out of 100)")
        ax.set_xticks(x,[str(i+1) for i in x])
        ax.set_xlabel("Independent parent seed (63801 to 63808)",labelpad=9)
        ax.set_ylim(0,108)
        ax.set_yticks([0,20,40,60,80,100])
        handles=[]
        for i,(arm,color,tag) in enumerate([("parent",GRAY,"Parent"),("constant",BLUE,"Kept rate at 0.0001"),
                                            ("reduced",GREEN,"Reduced rate to 0.00003")]):
            values=[r[arm+"_"+metric] for r in rows]
            h=ax.bar(x+(i-1)*.265,values,.24,color=color,label=tag)
            handles.append(h)
            for j,v in enumerate(values):
                if v==0:
                    ax.text(x[j]+(i-1)*.265,1,"0",fontsize=11,ha="center",color=color)
    finish(fig,"forks","Every endpoint faced the same 100 new starts. Both continuations reset the optimizer. The original selected walker is excluded.",
           "walker_forks walker_forks_summary",handles)


def grip_test():
    data=read("grip")
    name=sel(read("walker_test"),classroom=1)[0]["name"]
    fig,(a,b)=new("What if the walker had equal grip on both feet?",
        "All four settings used the same 30 new starts and frozen controllers. Only the right and left foot friction coefficients changed.",
        "Two feet, four surfaces",2,left=.16,wspace=.29)
    handles=[]
    tags=["upright","shared",name]
    for ax,k in ((a,"finish"),(b,"goal")):
        ax.grid(False,axis="y")
        ax.grid(True,axis="x",color=GRID)
        ax.set_xlim(0,33)
        ax.set_xticks([0,5,10,15,20,25,30])
        ax.set(yticks=np.arange(4),yticklabels=["0.9 R, 1.9 L","Both 1.9","Both 0.9","1.9 R, 0.9 L"],ylim=(3.5,-.6))
        ax.set_title("Twenty-second finishes" if k=="finish" else "Full gait goals")
        for j,(r,label,color) in enumerate(zip(tags,["Upright bonus 3","Shared actor","Selected gait"],[GOLD,PURPLE,BLUE])):
            values=[round(30*sel(data,name=r,case=c)[0][k]) for c in ["original","equal_high","equal_low","reversed"]]
            hh=ax.barh(np.arange(4)+.24*(j-1),values,color=color,label=label,height=.201)
            ax.bar_label(hh,fmt="%g",padding=4,fontsize=12)
            if ax is a:
                handles.append(hh)
        ax.set_xlabel("Successful starts out of 30",labelpad=8)
    finish(fig,"grip","The first row is the training body. The second matches Gymnasium’s default Walker2d-v5 feet. Equal grip during training remains an open question.",
           "grip walker_test walker_transfer",handles)


def more_rates():
    scores=read("mc_extended_test")
    data=read("mc_extended_rates")
    fig,(a,b)=new("Did the first search stop too early?",
        "The tuning grid gained three larger step sizes. Another five matched seeds tested the chosen rates and the original comparison PPO.",
        "Monte Carlo step sizes",2,wspace=.28)
    handles=[]
    a.set_title("Tuning score at round 256 (m)")
    b.set_title("New comparison at round 512 (m)")
    for kind,name,color in SCHOOLS[:2]:
        rows=sorted(sel(data,method=kind),key=lambda r:r["rate"])
        assert len(rows)==7
        rates=[r["rate"] for r in rows]
        y=[r["score"] if r["score"]!="" else np.nan for r in rows]
        handles.append(line(a,range(7),y,color,name,"o" if kind=="MC" else "s"))
    a.axvline(3.5,color=GRAY,lw=1.4,linestyle="--")
    a.set(xticks=np.arange(7),xticklabels=[format(x*1000,'g') for x in rates])
    a.set_xlabel("Learning rate in thousandths",labelpad=10)
    b.set_xticks([0,1,2],["REINFORCE","With baseline","PPO"])
    for j,(kind,name,color) in enumerate([*SCHOOLS[:2],SCHOOLS[-1]]):
        y=[r["score"] for r in sel(scores,method=kind)]
        assert len(y)==5
        b.scatter(j+np.linspace(-.16,.16,5),y,s=63,color=color,zorder=3)
        b.plot([j-.24,j+.24],[np.mean(y)]*2,color=INK,lw=2)
    for ax in (a,b):
        ax.axhline(0,color=INK,lw=1)
    finish(fig,"rates","The dashed line separates the original and extra rates. Each marker at right is one training seed. Black bars show means.",
           "mc_extended_rates mc_extended_screen mc_extended_test",handles)

def gallery():
    head='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Figures from The Impossible Olympics</title><style>
body{margin:0;background:#f4f7f8;color:#142c40;font:18px/1.48 Arial,sans-serif}
main{max-width:1320px;width:95%;margin:auto}h1{margin:1.7em auto .15em;color:#06294a}
nav{margin:1.2em auto}a{color:#006e95;text-underline-offset:.22em}nav a{display:block;margin:.25em 0}
figure{margin:4.4em auto 0}img{display:block;width:100%;height:auto}figcaption{padding:.8em 0;line-height:1.65}
figcaption a{margin-right:1.2em}footer{margin:3em 0}#intro{max-width:41em}
</style><main id="index"><h1>The Impossible Olympics</h1>
<p id="intro">Every figure has a downloadable image and the underlying data. Distances use metres. The labels distinguish training seeds, starts and repeated comparisons. <a href="../tables/report_values.csv">View the numbers by report page</a>.</p>'''
    body,navigation=[],[]
    for i,item in enumerate(catalog):
        k=item["key"]
        title=html.escape(item["title"])
        links=" ".join(f'<a href="../tables/{n}.csv">{n}.csv</a>' for n in item["files"])
        assert all((TABLES/(n+".csv")).is_file() for n in item["files"])
        navigation.append(f'<a href="#{k}">{i+1}. {title}</a>')
        body.append(f'<figure id="{k}"><img src="{k}.svg" loading="lazy" width="1920" height="1080" alt="{title}. {html.escape(item["note"])}">'
                    f'<figcaption><a href="#index">Return to index</a><a href="{k}.png">Download PNG</a>{links}</figcaption></figure>')
    (OUT/"index.html").write_text(head+'<nav>'+"".join(navigation)+'</nav>'+"".join(body)+'<footer>University of Haifa, reinforcement learning project</footer></main></html>')
    (OUT/"manifest.json").write_text(json.dumps(catalog,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--available",action="store_true")
    only=p.parse_args().available
    for fn in (curves,algorithms,baseline,components,more_rates,noise,pairs,events,influence,recovery,replication,bank_check,new_rewards,checkpoint_choice,walker_selection,walkers,stride,survival,walker_forks,grip_test,long_race,lengths):
        try:
            fn()
        except FileNotFoundError:
            if not only:
                raise
    gallery()

