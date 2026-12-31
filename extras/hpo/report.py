"""Rebuild local status and presentation evidence from append-only study receipts."""
from collections import Counter, defaultdict
from datetime import datetime
from statistics import fmean
from time import time

import numpy as np

from hpo import design, queue
from hpo.score import comparison, paired
from tier1.common import read, safe_write, save, sha, stamp, write_csv


def ci(values):
    a=np.asarray(values,dtype=float)
    rng=np.random.default_rng(26012)
    boot=a[rng.integers(len(a),size=(3000,len(a)))].mean(axis=1)
    return float(a.mean()),*map(float,np.percentile(boot,[2.5,97.5]))


def interval(family, rows, ref):
    metric="metres" if queue.track(family)=="physics" else "legal"
    keys=defaultdict(list)
    for a,b in paired(rows,ref):
        if a["case"]!="earth":
            keys[a["key"]].append(a[metric]-b[metric])
    return ci([fmean(v) for v in keys.values()])


def save_text(path, text):
    safe_write(path,lambda f:f.write(text.encode()),replace=True)


def curves_plot(rows,path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    for f,ax in zip(design.BASE,axes.flat):
        groups=defaultdict(list)
        for r in rows:
            if r["family"]==f and r["phase"]=="dev":
                groups[r["block"],r["method"],r["recipe"],r["age"]].append(r["score"])
        for b,m,c in sorted({(b,m,c) for b,m,c,a in groups}):
            points=sorted((age,fmean(s)) for (bb,mm,cc,age),s in groups.items() if (b,m,c)==(bb,mm,cc))
            ax.plot([a/1e6 for a,s in points],[s for a,s in points],marker=".",label=f"{b} {m} {c}")
        if len(ax.lines)<=12 and ax.lines:
            ax.legend(fontsize=6)
        ax.set(title=f,xlabel="New decisions (millions)",ylabel="Metres" if queue.track(f)=="physics" else "Legal finish fraction")
    fig.savefig(path,dpi=125)
    plt.close(fig)


def scored_files(c):
    paths=[p for p in (c.root/"runs").glob("*/*.json") if p.name.startswith(("dev-","independent-"))]
    paths += [p for p in (c.root/"athletes").glob("*/*.json") if p.name.startswith(("validation-","independent-","stress-"))]
    return sorted(paths)


def publish(c, mode, usage):
    statuses=[]
    admitted=set(c.state["admitted"])
    for b in c.blocks:
        if b["id"] not in admitted:
            state="registered"
            reason="Awaiting dispatch or a diagnostic trigger"
        else:
            complete=queue.evidence(c.root,b)
            state="complete" if complete is not None else "partial" if mode in ("main","final") else "running"
            rejected=c.root/"invalid"/f"{b['id']}-{b['end']}-dev.json"
            if rejected.is_file():
                state="invalid"
                reason=read(rejected)["reason"]
            else:
                reason="Matched endpoint scored" if complete is not None else "Full matched endpoint unavailable at this snapshot"
        jobs=design.lanes(b)
        status={"block":b["id"],"family":b["family"],"state":state,"reason":reason,
                "end":b["end"],"workers":len(jobs)}
        if state!="registered":
            ages=design.milestones(b["family"],b["end"])
            status["common_age"]=max((a for a in ages if queue.evidence(c.root,b,a) is not None),default=0)
        statuses.append(status)
    live=[x for x in statuses if x["state"] in ("running","partial")]
    eta={}
    for b in c.blocks:
        if any(x["block"]==b["id"] for x in live):
            seconds=c.remaining(b,b["end"])/max(1,c.workers-1)
            eta[b["id"]]=round(seconds/3600,2)
    completed=[x for x in statuses if x["state"]=="complete"]
    save(c.local/"status.json",dict(time=stamp(),active=len(c.active),resources=usage,
          complete=completed,running=live,estimated_hours_at_full_capacity=eta,
          failed_attempts=c.failed,nominations=c.state["nominations"]),replace=True)
    # Six-hour packages plus milestones. Keep actual evidence snapshots append-only.
    sig=tuple(x["block"] for x in completed)
    previous=getattr(c,"previous_report",None)
    if mode=="status":
        if previous is not None and previous[0]==sig and time()-previous[1]<6*3600:
            return
    out=c.root/"reports"/(mode if mode!="status" else f"progress-{int(time())}")
    if out.exists():
        out=c.root/"reports"/f"{mode}-{int(time())}"
    out.mkdir(parents=True)
    rows=[]
    for b in c.blocks:
        if b["id"] not in admitted:
            continue
        for age in design.milestones(b["family"],b["end"]):
            scores=queue.contrasts(c.root,b,age)
            if scores is not None:
                rows.extend(dict(block=b["id"],family=b["family"],phase="dev",age=age,**r) for r in scores)
        if b.get("focus")=="confirm":
            scores=queue.contrasts(c.root,b,split="independent")
            if scores:
                rows.extend(dict(block=b["id"],family=b["family"],phase="independent",age=b["end"],**r) for r in scores)
    if rows:
        write_csv(out/"paired-curves.csv",rows)
        if len(rows)>=3:
            curves_plot(rows,out/"learning-curves.png")
    if statuses:
        write_csv(out/"blocks.csv",[dict(x,common_age=x.get("common_age",0)) for x in statuses])
    confirmations=[]
    for b in c.blocks:
        if b.get("focus")=="confirm":
            scores=queue.contrasts(c.root,b,split="independent")
            if scores:
                for (m,l),pairs in queue.grouped(scores).items():
                    mean,lo,hi=ci([x["gain"] for x in pairs])
                    speed,sl,sh=ci([x["speed"] for x in pairs])
                    confirmations.append(dict(block=b["id"],method=m,recipe=l,seeds=len(pairs),
                        paired_effect=mean,ci_low=lo,ci_high=hi,paired_speed=speed,speed_low=sl,speed_high=sh,
                        favored=sum(x["gain"]>0 for x in pairs),all_guards=all(x["safe"] for x in pairs)))
    if confirmations:
        write_csv(out/"recipe-confirmation.csv",confirmations)
    interaction=[]
    for b in c.blocks:
        if len(b["methods"])!=2 or b["id"] not in admitted:
            continue
        split="independent" if b.get("focus")=="confirm" else "dev"
        data=queue.evidence(c.root,b,split=split)
        if data is None:
            continue
        a,z=b["methods"]
        for recipe in b["recipes"]:
            if recipe=="base":
                continue
            metric="metres" if queue.track(b["family"])=="physics" else "legal"
            for seed in b["seeds"]:
                def paired_change(left,right):
                    return fmean(x[metric]-y[metric] for x,y in paired(data[left],data[right]) if x["case"]!="earth")
                baseline=paired_change((z,"base",seed),(a,"base",seed))
                tuned=paired_change((z,recipe,seed),(a,recipe,seed))
                interaction.append(dict(block=b["id"],split=split,seed=seed,recipe=recipe,metric=metric,
                    first=a,second=z,method_effect_at_default=baseline,method_effect_at_tuned=tuned,
                    interaction=tuned-baseline))
    if interaction:
        write_csv(out/"method-by-recipe.csv",interaction)
    finalists=[]
    for d in sorted((c.root/"athletes").glob("*")):
        if not (d/"seal.json").is_file():
            continue
        seal=read(d/"seal.json")
        for split in ("independent","stress"):
            paths=[d/f"{split}-{i}.json" for i in range(len(seal["participants"]))]
            if not all(p.is_file() for p in paths):
                continue
            results=[read(p)["rows"] for p in paths]
            f=seal["participants"][0]["family"]
            for label,ref in zip(seal["labels"][1:],results[1:],strict=True):
                effect,low,high=interval(f,results[0],ref)
                finalists.append(dict(athlete=d.name,age=seal["age"],panel=split,reference_label=label,
                       effect=effect,ci_low=low,ci_high=high,**comparison(f,results[0],ref)))
    if finalists:
        write_csv(out/"fixed-athletes.csv",finalists)
    events=[]
    for path in scored_files(c):
        raw=read(path)
        cases=defaultdict(list)
        for row in raw["rows"]:
            cases[row["case"]].append(row)
        for case,rs in cases.items():
            running="survive" in rs[0]
            events.append(dict(receipt=str(path.relative_to(c.root)),case=case,n=len(rs),
                finishes=sum(r["survive" if running else "legal"] for r in rs),
                distance=fmean(r["metres"] for r in rs),
                response=fmean(r.get("response",0.) for r in rs) if running else None,
                recovery=fmean(r.get("recovery",0.) for r in rs) if running else None,
                legal_prefix=fmean(r["prefix"] for r in rs) if not running else None,
                failures=dict(Counter(r["failure"] for r in rs)) if not running else None))
    if events:
        write_csv(out/"cases.csv",events)
    ages={}
    for p in (c.root/"runs").glob("*"):
        ages[p.name]=max((int(q.stem.split("-")[-1]) for q in p.glob("policy-*.json")),default=0)
    receipts={}
    for path in (c.root/"runs").glob("*"):
        for f in path.glob("*.json"):
            if f.name.startswith(("policy-","state-","dev-","independent-")):
                receipts[str(f.relative_to(c.root))]=sha(f)
    eval_counts=[read(p) for p in scored_files(c)]
    log=c.local/"worker-time.jsonl"
    import json
    bill=[json.loads(x) for x in log.read_text().splitlines()] if log.is_file() else []
    save(out/"provenance.json",dict(when=stamp(),registration=sha(c.root/"registration.json"),
         receipts=receipts,resources=usage,latest_scored_checkpoints=ages,
         training_decisions_at_latest_verified_states=sum(c.progress(i).get("age",0) for i in ages),
         training_worker_seconds=sum(r["seconds"] for r in bill if r["task"].startswith("fit-")),
         scoring_commands=sum(r["commands"] for r in eval_counts),
         scoring_worker_seconds=sum(r["seconds"] for r in eval_counts),failed=c.failed))
    lines=["# Deadline PPO campaign", "", f"Snapshot {stamp()}", "",
           f"- {len(completed)} matched blocks reached and scored their full endpoints.",
           f"- {len(live)} admitted blocks await a complete endpoint.",
           f"- {sum(x['state']=='registered' for x in statuses)} blocks remain registered.",
           f"- {len(finalists)} fixed-athlete comparisons have complete independent receipts.",
           "", "## Completed comparisons", ""]
    lines.extend(f"- {x['block']} reached {x['end']:,} decisions per run." for x in completed)
    if not completed:
        lines.append("First paired comparisons are in progress.")
    lines.extend(["","## Presentation evidence",""])
    for x in finalists:
        if x["panel"]=="independent":
            lines.append(f"- {x['athlete']} vs {x['reference_label']}: paired gain {x['effect']:.3f} "
                         f"[{x['ci_low']:.3f}, {x['ci_high']:.3f}]. See all-start finishes and joint pace in fixed-athletes.csv.")
    if not finalists:
        lines.append("Use the completed matched comparisons. Fixed-athlete confirmation has not closed in this snapshot.")
    lines.extend(["","Resume with the registered worktree and the launch command in the local handover.",
                  "Keep original archives and protected evaluation panels in place.",""])
    save_text(out/"README.md","\n".join(lines))
    save_text(c.local/"LATEST.md",str(out)+"\n\n"+"\n".join(lines))
    if mode == "status":
        c.previous_report = (sig, time())
