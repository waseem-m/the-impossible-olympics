"""Build compact review evidence from the independently scored receipts."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from shutil import copyfile
from statistics import fmean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tier1.common import read, rows, save, sha, write_csv
from refinement import endpoint_review, provenance

STUDIES=(
    ("B","three-hour-hurdles","three-hour-eval-b",13_369_344),
    ("A","three-hour-earth-a","three-hour-eval-a",3_000_000),
    ("Leap","three-hour-earth-leap","three-hour-eval-leap",12_696_480),
    ("Earth correction","three-hour-correction-earth","three-hour-correction-eval-earth",25_427_968),
    ("Switch correction","three-hour-correction-switch","three-hour-correction-eval-switch",19_857_408),
    ("Launch-only correction","three-hour-correction-launch","three-hour-correction-eval-launch",25_427_968),
)
PUBLISH=("summary.csv","stitched.csv","panels.csv","selection.json","pairs.json",
         "complete.json","registration.json")
COLORS=("#a24d22","#087974")


def costs(raw,spec):
    name,fit,ev,old=spec
    fitting,scoring=raw/fit,raw/ev
    complete=fitting/"complete.json"
    if not complete.is_file():
        return [], None
    r=read(complete)
    workers=[]
    for rec in sorted(r["results"],key=lambda x:x.get("name",f'{x.get("seed")}-{x.get("variant")}')):
        if name=="B":
            n=rec["name"]
            age=rec["fit"]["age"]
            added=rec["fit"]["commands"]
            repeated=rec["validation"]["commands"]
            seconds=rec["fit"]["seconds"]+rec["validation"]["seconds"]
            end=fitting/n/f"{age}-recovery.json"
            checkpoint=read(end)["weights"] if end.exists() else None
            recover=read(end)["sha256"] if end.exists() else None
        elif name in ("A","Leap"):
            n=rec["name"]
            age=rec["age"]
            added,repeated,seconds=(rec[k] for k in ("new_commands","verification_commands","seconds"))
            end=fitting/n/f"age-{age:03}"/"complete.json"
            checkpoint,recover=(read(end)[k] for k in ("policy","resume"))
        else:
            n=f'{rec["seed"]}-{rec["variant"]}'
            age=rec["age"]
            added,repeated,seconds=age*3000,0,rec["seconds"]
            end=fitting/n/f"age-{age:03}"/"complete.json"
            c=read(end)
            checkpoint,recover=c["sha256"],c["resume"]
            assert sum(c["exposure"])==added
        workers.append(dict(study=name,career=n,last_age=age,new_commands=added,
                            inherited_decisions=old,lifetime_decisions=old+added,
                            repeated_commands=repeated,worker_seconds=seconds,
                            policy=checkpoint,recovery=recover))
    ev_path=scoring/"complete.json"
    ev_data=read(ev_path) if ev_path.is_file() else {}
    ev_commands=ev_data.get("commands",ev_data.get("curves_commands",0)+ev_data.get("verification_commands",0))
    return workers,dict(study=name,fit_wall_seconds=r["seconds"],evaluation_seconds=ev_data.get("seconds"),
                        scoring_commands=ev_commands,new_commands=sum(w["new_commands"] for w in workers),
                        repeated_commands=sum(w["repeated_commands"] for w in workers),
                        summed_worker_seconds=sum(w["worker_seconds"] for w in workers),
                        fit_receipt=sha(complete),evaluation_receipt=sha(ev_path) if ev_path.is_file() else None)


def hurdle_extras(scoring,dest):
    end={}
    for x in read(scoring/"independent.json"):
        i=x["item"]
        if i["age"] is not None:
            end[i["name"]]=max(end.get(i["name"],0),i["age"])
    chosen={x["item"]["name"]:x["rows"] for x in read(scoring/"independent.json")
            if x["item"]["age"] is not None and x["item"]["age"]==end[x["item"]["name"]]}
    seed_blocks=sorted({n.split("-")[0] for n in chosen})
    results=[]
    for panel in ("all","ordinary","height","spacing","both"):
        for seed in (*seed_blocks,"all"):
            blocks=seed_blocks if seed=="all" else [seed]
            pairs=Counter()
            for s in blocks:
                w,z=([r for r in chosen[f"{s}-{arm}"] if panel=="all" or r["panel"]==panel]
                     for arm in ("wide","wideShort"))
                for a,b in zip(w,z,strict=True):
                    assert (a["key"],a["panel"],a["start"],a["physics"])==(b["key"],b["panel"],b["start"],b["physics"])
                    pairs["wide_legal"]+=a["legal"]
                    pairs["short_legal"]+=b["legal"]
                    if a["legal"] and (not b["legal"] or a["stop"]<b["stop"]):
                        pairs["wide_win"]+=1
                    elif b["legal"] and (not a["legal"] or b["stop"]<a["stop"]):
                        pairs["short_win"]+=1
                    else:
                        pairs["tie" if a["legal"] and b["legal"] else "no_winner"]+=1
            results.append(dict(panel=panel,seed=seed,**{k:pairs[k] for k in
                            ("wide_legal","short_legal","wide_win","short_win","tie","no_winner")}))
    write_csv(dest/"paired-last.csv",results)

    areas=[]
    groups=defaultdict(list)
    for r in rows(scoring/"stitched.csv"):
        groups[r["name"]].append((int(r["age"]),int(r["finishes"])/int(r["n"])))
    for n,series in sorted(groups.items()):
        for cutoff in (0,1536):
            data=sorted((a,y) for a,y in series if a>=cutoff)
            if len(data)<2:
                continue
            integral=sum(.5*(y+v)*(b-a) for (a,y),(b,v) in zip(data,data[1:]))
            areas.append(dict(name=n,from_age=data[0][0],to_age=data[-1][0],
                              normalized_auc=integral/(data[-1][0]-data[0][0])))
    write_csv(dest/"areas.csv",areas)


def plot_curves(available, out):
    fig,axes=plt.subplots(len(available),2,figsize=(11,3.0*len(available)),layout="constrained",squeeze=False)
    for (title,scoring), (left,right) in zip(available,axes,strict=True):
        if (scoring/"stitched.csv").is_file():
            data=rows(scoring/"stitched.csv")
            for r in data:
                n=r["name"]
                r["variant"]=n.split("-")[-1] if title=="B" else n.split("-")[1] if title=="A" else "native"
                if title=="A":
                    r["variant"]={"cell0":"γ .990","cell1":"γ .998"}[r["variant"]]
        else:
            data=[r for r in rows(scoring/"summary.csv") if r["split"]=="validation" and
                  r["event"]==("to_moon" if title=="Switch correction" else "earth")]
            for r in data:
                r["distance"]=r["metres"]
        series=defaultdict(list)
        for r in data:
            series[(r["variant"],r["name"])].append(r)
        for idx, variant in enumerate(dict.fromkeys(v for v,_ in series)):
            by_age=defaultdict(list)
            col=COLORS[idx%len(COLORS)]
            for group in (g for (v,_),g in series.items() if v==variant):
                group.sort(key=lambda r:int(r["age"]))
                age=[int(r["age"]) for r in group]
                finish=[100*int(r["finishes"])/int(r["n"]) for r in group]
                distance=[float(r["distance"]) for r in group]
                for a,b,c in zip(age,finish,distance,strict=True):
                    by_age[a].append((b,c))
                left.plot(age,finish,color=col,alpha=.24)
                right.plot(age,distance,color=col,alpha=.24)
            age=sorted(by_age)
            left.plot(age,[fmean(x[0] for x in by_age[a]) for a in age],color=col,label=variant,marker=".",lw=2.)
            right.plot(age,[fmean(x[1] for x in by_age[a]) for a in age],color=col,marker=".",lw=2.)
        left.set(title=title+" · finish",ylabel="Finishes (%)",ylim=(-2,102))
        right.set(title=title+" · distance",ylabel="All-start metres")
        if title=="Switch correction":
            left.set_title(title+" · Moon finish"); right.set_title(title+" · Moon distance")
        boundary={"B":1536,"A":1000,"Leap":300}.get(title)
        for ax in (left,right):
            ax.set_xlabel("PPO rollout updates")
            ax.grid(alpha=.25)
            ax.spines[["right","top"]].set_visible(False)
            if boundary:
                ax.axvline(boundary,color="#737b86",linestyle=":",lw=1.2)
        left.legend(loc="best",fontsize=8)
    fig.suptitle("Biped learning curves on fixed development panels")
    fig.savefig(out/"learning.png",dpi=145)
    plt.close(fig)


def table(out, account, endpoints):
    lines=["# Fixed endpoints and costs","","## Measured cost","",
           "| Study | New fit decisions | Verification fit decisions | Summed worker min | Fit wall min | Eval commands | Eval wall min |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for a in account:
        duration="pending" if a["evaluation_seconds"] is None else f'{a["evaluation_seconds"]/60:.1f}'
        lines.append(f'| {a["study"]} | {a["new_commands"]:,} | {a["repeated_commands"]:,} | '
                     f'{a["summed_worker_seconds"]/60:.1f} | {a["fit_wall_seconds"]/60:.1f} | '
                     f'{a["scoring_commands"]:,} | {duration} |')
    for kind, data in endpoints:
        lines += ["",f"## {kind} · independent panel","",
                  "| Checkpoint | Age | Role / event | Finishes | Mean distance | Mean duration |",
                  "| --- | ---: | --- | ---: | ---: | ---: |"]
        for row in data:
            if row["split"]!="independent":
                continue
            seconds=row.get("seconds")
            metric=f"{float(seconds):.2f} s" if seconds else "—"
            lines.append(f'| {row["name"]} | {row["age"] or "—"} | {row.get("role",row.get("event"))} | '
                         f'{row["finishes"]}/{row["n"]} | {float(row.get("distance",row.get("metres"))):.2f} m | {metric} |')
    (out/"TABLES.md").write_text("\n".join(lines)+"\n")


def run(raw,out):
    out.mkdir(exist_ok=True)
    workers=[]; account=[]; endpoints=[]; available=[]; receipts={}
    for spec in STUDIES:
        name,fit,ev,_=spec
        training,timing=costs(raw,spec)
        if timing:
            account.append(timing)
            workers+=training
        scoring=raw/ev
        if not (scoring/"complete.json").is_file():
            continue
        dest=out/ev.removeprefix("three-hour-")
        dest.mkdir()
        for filename in PUBLISH:
            original=scoring/filename
            if original.is_file():
                if filename=="registration.json":
                    # Public copy contains only hashes and protocol metadata.
                    value=read(original)
                    value.pop("items",None)
                    value.pop("frozen",None)
                    save(dest/filename,value)
                else:
                    copyfile(original,dest/filename)
        if name=="B":
            hurdle_extras(scoring,dest)
        receipts[ev]={f.name:sha(f) for f in sorted(scoring.glob("*.json"))}
        available.append((name,scoring))
        endpoints.append((name,rows(scoring/"summary.csv")))
    medley=raw/"three-hour-medley-ablation"
    if (medley/"complete.json").is_file():
        timing=read(medley/"complete.json")
        block=out/"medley-ablation"
        block.mkdir()
        for f in ("summary.csv","complete.json","registration.json"):
            copyfile(medley/f,block/f)
        account.append(dict(study="Medley ablation",fit_wall_seconds=0,
                            evaluation_seconds=timing["seconds"],scoring_commands=timing["commands"],
                            new_commands=0,repeated_commands=0,summed_worker_seconds=0,fit_receipt=None,
                            evaluation_receipt=sha(medley/"complete.json")))
        receipts["three-hour-medley-ablation"]=timing["hashes"]
    if workers:
        write_csv(out/"workers.csv",workers)
        write_csv(out/"cost.csv",account)
    save(out/"receipts.json",receipts)
    provenance.publish(raw,out,STUDIES,workers)
    review=raw/"pr33-fixed-endpoint-review/raw.json"
    if review.is_file():
        endpoint_review.publish(review,out)
    table(out,account,endpoints)
    if available:
        plot_curves(available,out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("destination",type=Path)
    a=p.parse_args()
    run(a.source,a.destination)
