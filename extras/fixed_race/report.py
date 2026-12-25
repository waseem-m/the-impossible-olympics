"""Create append-only presentation evidence from the registered independent panel."""
from collections import Counter
from pathlib import Path
import csv

import numpy as np
from tier1.common import read, save, stamp


def metric(rows):
    success=[r for r in rows if r["finish"]]
    return dict(n=len(rows),finishes=len(success),rate=len(success)/len(rows),
                pace=float(np.mean([r["distance"]/r["time"] for r in success])) if success else None,
                progress=float(np.mean([min(1,r["metres"]/r["distance"]) for r in rows])),
                lower_progress=float(np.quantile([min(1,r["metres"]/r["distance"]) for r in rows],.1)),
                failures=dict(Counter(r["failure"] for r in rows if not r["finish"])))


def paired(rows, refs):
    identifiable=lambda r:(r["tier"],r["key"])
    lookup={identifiable(r):r for r in refs}
    wins=losses=ties=neither=0
    dy=[]
    dx=[]
    reference_pace=[]
    for a in rows:
        b=lookup[identifiable(a)]
        assert a["physics"]==b["physics"] and a["start"]==b["start"]
        assert a.get("sections")==b.get("sections") and a.get("layout")==b.get("layout")
        dy.append(int(a["finish"])-int(b["finish"]))
        if not a["finish"] and not b["finish"]:
            neither+=1
        elif a["finish"] and b["finish"]:
            dx.append(a["distance"]/a["time"]-b["distance"]/b["time"])
            reference_pace.append(b["distance"]/b["time"])
            wins+=a["time"]<b["time"]
            losses+=a["time"]>b["time"]
            ties+=a["time"]==b["time"]
        else:
            wins+=a["finish"]
            losses+=b["finish"]
    finish_ci,pace_ci=ci(dy,.025),ci(dx,.025)
    strict=practical=False
    if len(dx)>=20:
        lo_finish,lo_speed=finish_ci[0],pace_ci[0]
        strict=lo_finish>=0 and lo_speed>=0 and max(lo_finish,lo_speed)>0
        practical=(lo_finish>0 and lo_speed>=-.03*np.mean(reference_pace)) or (lo_speed>0 and lo_finish>=-.05)
    return dict(wins=wins,losses=losses,ties=ties,both_failed=neither,
                finish_change=float(np.mean(dy)),joint=len(dx),pace_change=float(np.mean(dx)) if dx else None,
                finish_ci=finish_ci,pace_ci=pace_ci,strict_pair=bool(strict),
                practical_pair=bool(practical),pace_limited=len(dx)<20)


def ci(values,alpha=.05):
    if not values:
        return None
    a=np.asarray(values)
    rng=np.random.default_rng(648)
    draws=a[rng.integers(len(a),size=(2000,len(a)))].mean(axis=1)
    return np.quantile(draws,[alpha/2,1-alpha/2]).tolist()


def table(path,rows):
    if rows:
        with path.open("x") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def publish(root,roster,calibration,mode):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from datetime import datetime, timezone
    suffix=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S-%f")
    out=root/"reports"/f"{mode}-{suffix}"
    out.mkdir(parents=True)
    results=[]
    contrasts=[]
    notes=["# Fixed-distance robustness benchmark","",f"Snapshot {stamp()}",""]
    for group,card in calibration.items():
        if not card["qualified"]:
            notes.append(f"- {group} did not qualify in calibration.")
            continue
        if group.endswith("running"):
            calibration_rows=[]
            seen=set()
            for scenario in sorted((root/card["attempt"]/group).glob("*.json")):
                if scenario.name.endswith(".error.json"):
                    continue
                row=next((r for r in read(scenario)["rows"] if r["tier"]=="ordinary"),None)
                if row is not None and row["distance"] not in seen:
                    calibration_rows.append(row)
                    seen.add(row["distance"])
            if calibration_rows:
                fig,ax=plt.subplots(figsize=(10,3),layout="constrained")
                calibration_rows.sort(key=lambda r:r["distance"])
                for y,row in enumerate(calibration_rows):
                    ax.hlines(y,0,row["distance"],color="#777")
                    ax.plot(row["distance"],y,"|",ms=20,color="black")
                    for section in row["sections"]:
                        ax.barh(y,section["end"]-section["start"],left=section["start"],height=.42,
                                color=("#627fa3","#a9dbed","#eab37e")[section["law"]-1])
                        ax.text((section["end"]+section["start"])/2,y,f'{section["strength"]:.2f}×',
                                ha="center",va="center",fontsize=8)
                ax.set(xlabel="Position (m)",yticks=range(len(calibration_rows)),
                       yticklabels=[str(r["distance"])+" m race" for r in calibration_rows])
                fig.savefig(out/f"{group}-calibration-courses.png",dpi=150)
                plt.close(fig)
        packets={p.stem:read(p)["rows"] for p in sorted((root/"independent"/group).glob("*.json"))
                 if not p.name.endswith(".error.json")}
        notes.append(f"- {group}: {len(packets)} scored policies, {card['line']} m, {card['cap']} s cap.")
        if not packets:
            continue
        fig,(ax,finish)=plt.subplots(1,2,figsize=(13,5),layout="constrained")
        primary={i:[r for r in rs if r["tier"]=="ordinary"] for i,rs in packets.items()}
        points={i:metric(rs) for i,rs in primary.items()}
        frontier={i for i,m in points.items() if m["pace"] is not None and not any(
            n["pace"] is not None and n["pace"]>=m["pace"] and n["rate"]>=m["rate"]
            and (n["pace"]>m["pace"] or n["rate"]>m["rate"]) for n in points.values())}
        for i,rs in packets.items():
            label=roster[i]["name"]
            for tier in ("nominal","ordinary","hard"):
                subset=[r for r in rs if r["tier"]==tier]
                if subset:
                    results.append(dict(group=group,policy=label,checkpoint=roster[i]["checksum"],tier=tier,
                                        observed_frontier=i in frontier if tier=="ordinary" else False,**metric(subset)))
            m=points[i]
            if m["pace"] is not None:
                rate_ci=ci([int(r["finish"]) for r in primary[i]])
                pace_ci=ci([r["distance"]/r["time"] for r in primary[i] if r["finish"]])
                x,y=m["pace"],m["rate"]
                ax.errorbar(x,y,xerr=[[max(0,x-pace_ci[0])],[max(0,pace_ci[1]-x)]],
                            yerr=[[max(0,y-rate_ci[0])],[max(0,rate_ci[1]-y)]],
                            fmt="o",alpha=1 if i in frontier else .35)
                if i in frontier:
                    ax.annotate(label,(x,y),fontsize=8)
            if i in frontier:
                times=sorted(r["time"] for r in primary[i] if r["finish"])
                finish.step([0,*times,card["cap"]],[0,*[k/m["n"] for k in range(1,len(times)+1)],m["rate"]],
                            where="post",label=label)
        refs=[i for i in packets if not roster[i].get("weights")]
        refs=sorted(refs,key=lambda i:(points[i]["rate"],points[i]["pace"] or 0),reverse=True)[:3]
        for i,rs in primary.items():
            for j in refs:
                if i!=j:
                    contrasts.append(dict(group=group,policy=roster[i]["name"],reference=roster[j]["name"],
                                          **paired(rs,primary[j])))
        ax.set(xlabel="Speed among legal finishers (m/s)",ylabel="Finish fraction",ylim=(-.02,1.04))
        finish.set(xlabel="Race time (s)",ylabel="Probability of finishing by time",ylim=(0,1.04))
        if frontier:
            finish.legend(fontsize=7)
        fig.savefig(out/f"{group}-frontier.png",dpi=150)
        plt.close(fig)
        demo=sorted((root/"demo"/group).glob("*.json"))
        demo=[p for p in demo if not p.name.endswith(".error.json")]
        if demo:
            rs=read(demo[0])["rows"]
            fig,axes=plt.subplots(len(rs),1,figsize=(9,2.2*len(rs)),layout="constrained")
            for panel,r in zip(axes,rs):
                panel.set(xlim=(0,r["distance"]),title=r["tier"],xlabel="Track position (m)")
                for s in r.get("sections",[]):
                    panel.axvspan(s["start"],s["end"],alpha=.25,color=("skyblue","cyan","orange")[s["law"]-1])
                    panel.text((s["start"]+s["end"])/2,.7,f'{("Gravity","Friction","Drive")[s["law"]-1]} {s["strength"]:.2f}×',ha="center")
                for x,h in r.get("layout",[]):
                    panel.vlines(x,0,h/100,color="black",lw=3)
                x=r.get("trajectory_x",[])
                if x:
                    panel.plot(x,np.linspace(.01,.22,len(x)),color="#395a9d",lw=.8)
            fig.savefig(out/f"{group}-courses.png",dpi=150)
            plt.close(fig)
        sf=[p for p in (root/"sensitivity"/group).glob("*.json") if not p.name.endswith(".error.json")]
        if sf:
            reduced=[]
            for p in sf:
                subsets={}
                for row in read(p)["rows"]:
                    key=(row.get("factor"),row.get("level",row["tier"]))
                    subsets.setdefault(key,[]).append(row)
                for (factor,level),rs in subsets.items():
                    reduced.append(dict(policy=roster[p.stem]["name"],factor=factor,level=level,
                                        completion_interval=ci([int(r["finish"]) for r in rs]),
                                        pace_interval=ci([r["distance"]/r["time"] for r in rs if r["finish"]]),
                                        **metric(rs)))
            table(out/f"{group}-sensitivity.csv",reduced)
            factors=list(dict.fromkeys(r["factor"] for r in reduced))
            fig,axes=plt.subplots(len(factors),2,figsize=(12,3*len(factors)),layout="constrained",squeeze=False)
            for (a,b),factor in zip(axes,factors):
                for policy in sorted({r["policy"] for r in reduced}):
                    rs=[r for r in reduced if r["factor"]==factor and r["policy"]==policy]
                    levels=[str(r["level"]) for r in rs]
                    a.plot(levels,[r["rate"] for r in rs],"o-",label=policy)
                    a.fill_between(levels,*zip(*(r["completion_interval"] for r in rs)),alpha=.12)
                    b.plot(levels,[r["pace"] for r in rs],"o-",label=policy)
                    bounds=[r["pace_interval"] if r["pace_interval"] else (np.nan,np.nan) for r in rs]
                    b.fill_between(levels,*zip(*bounds),alpha=.12)
                label=("Combined" if factor is None else {1:"Gravity",2:"Friction",3:"Drive"}.get(factor,str(factor)))
                a.set(title=label,ylabel="Finish fraction",ylim=(0,1.03))
                b.set(title=label,ylabel="Finisher speed (m/s)")
            axes[0][0].legend(fontsize=7)
            fig.savefig(out/f"{group}-degradation.png",dpi=150)
            plt.close(fig)
    table(out/"leaderboard.csv",results)
    table(out/"paired.csv",contrasts)
    pilot = root/"geometry-pilot"
    if (pilot/"decision.json").exists():
        decision=read(pilot/"decision.json")
        notes.extend(["","## Matched hurdle geometry pilot",""])
        receipts=sorted(pilot.glob("summary-*.json"))
        if not receipts:
            notes.append("Registered comparison is in progress." if decision["admitted"] else "Pilot gate did not pass.")
        for receipt in receipts:
            numbers=read(receipt)
            age=int(receipt.stem.split("-")[-1])
            for row in numbers["paired_seeds"]:
                notes.append(f"- {age:,} decisions, seed {row['seed']}, randomized minus familiar "
                             f"{100*row['finish_change']:+.1f} percentage points, {row['joint']} joint finishes.")
        if receipts:
            notes.append("Intermediate and final checkpoints use separate scenario panels. Treat these as "
                         "matched endpoints rather than a same-panel learning curve.")
    followups=root/"followups"
    if (followups/"registration.json").exists():
        notes.extend(["","## Adaptive follow-ups",""])
        for decision in sorted(followups.glob("*/decision.json")):
            out=decision.parent
            done=read(out/"done.json") if (out/"done.json").exists() else {"state":"in progress"}
            notes.append(f'- {out.name} — {done["state"]}. {read(decision)["reason"]}')
            for independent in sorted(out.glob("independent-*.json")):
                result=read(independent)
                effects=", ".join(f'{r["seed"]}: {100*r["finish_change"]:+.1f} pp'
                                  for r in result["paired_seeds"])
                age=int(independent.stem.split("-")[-1])
                notes.append(f'  - {age:,} decisions, paired independent finish differences {effects}.')
    notes.extend(["","Frontiers are descriptive fixed-policy comparisons. Paired intervals control for matched starts.",
                  "Frontier plots condition speed on legal finishes. The companion curve uses all attempts."])
    (out/"README.md").write_text("\n".join(notes)+"\n")
    save(root/"latest-report.json",{"path":str(out),"mode":mode,"at":stamp()},replace=True)
