"""Produce review tables from the verified, compact extension evidence."""
import argparse
from datetime import datetime
from pathlib import Path
from statistics import fmean

from tier1.common import read, rows


def finish(row):
    return f'{row["finishes"]}/{row["n"]}'


def find(data, name, age):
    return next(r for r in data if r["name"]==name and int(r["age"])==age)


def delta(a,b,key):
    return float(a[key])-float(b[key])


def earth_a(data):
    yield "## A · Earth discount at 3M decisions"
    yield ""
    yield "| Training seed | Finish baseline → γ .998 | Distance baseline → γ .998 | Mean survival baseline → γ .998 |"
    yield "| ---: | ---: | ---: | ---: |"
    changes=[]
    for seed in (190451,190452):
        a,b = [find(data,f"A-cell{i}-{seed}",1000) for i in (0,1)]
        changes.append((delta(b,a,"finishes")/int(a["n"]),delta(b,a,"time"),float(a["metres"]),float(b["metres"])))
        yield (f'| {seed} | {finish(a)} → {finish(b)} | '
               f'{float(a["metres"]):.2f} → {float(b["metres"]):.2f} m | '
               f'{float(a["time"]):.2f} → {float(b["time"]):.2f} s |')
    gains,times,baseline,high = zip(*changes)
    pct = 100*(fmean(high)/fmean(baseline)-1)
    gate = ((fmean(gains)>=.15 and min(gains)>0) or (fmean(times)>=2 and min(times)>0)) and pct>=-5
    yield ""
    word = "met" if gate else "missed"
    yield (f"Raising γ changed the pooled 20-second finish rate by {100*fmean(gains):+.1f} pp, "
           f"mean survival by {fmean(times):+.2f} s, and mean distance by {pct:+.1f}%. "
           f"The extended endpoint {word} the original numerical screen. "
           "The original 900k decision remains the historical gate.")
    yield ""
    yield "[Per-seed learning table](a-learning.csv) · [Curve areas](a-areas.csv) · [Cost and parity](a-cost.json)"
    yield ""


def leap(data):
    yield "## Leap · native noise at 900k decisions"
    yield ""
    yield "| Training seed | Native finished | High noise finished | Native mean distance | High noise mean distance | Native versus frozen |"
    yield "| ---: | ---: | ---: | ---: | ---: | ---: |"
    parent=find(data,"Leap",0)
    improvement=[]
    for seed in (190461,190462):
        low,high=[find(data,f"{prefix}-{seed}",300) for prefix in ("seed","high")]
        gain=100*delta(low,parent,"metres")/float(parent["metres"])
        improvement.append(gain>=5 and int(low["finishes"])>=int(parent["finishes"]))
        yield (f'| {seed} | {finish(low)} | {finish(high)} | {float(low["metres"]):.2f} m | '
               f'{float(high["metres"]):.2f} m | {gain:+.1f}% |')
    yield ""
    p = float(parent["metres"])
    word = "met" if all(improvement) else "missed"
    yield (f"Frozen Leap finished {finish(parent)} at {p:.2f} m. Native noise {word} the "
           "requirement of at least 5% more distance with retained completion in both seed pairs.")
    yield ""
    yield "[Per-seed learning table](leap-learning.csv) · [Curve areas](leap-areas.csv) · [Cost and parity](leap-cost.json)"
    yield ""


def hurdles(out):
    evidence=out/"biped-gae"
    pairs=rows(evidence/"final-pairs.csv")
    ages=rows(evidence/"learning.csv")
    summary=read(evidence/"summary.json")
    yield "## B · Hurdle GAE at 1,536 updates"
    yield ""
    yield "| Continuation seed | Wide · λ .995 | WideShort · λ .95 | Wide − WideShort | Race wins Wide / WideShort |"
    yield "| ---: | ---: | ---: | ---: | ---: |"
    for r in (r for r in pairs if r["panel"]=="all"):
        yield (f'| {r["seed"]} | {r["legal_wide"]}/{r["n"]} | {r["legal_short"]}/{r["n"]} | '
               f'{float(r["delta_pp"]):+.1f} pp | {r["wide_win"]} / {r["short_win"]} |')
    yield ""
    yield "| Panel | Wide legal | WideShort legal | Wide − WideShort |"
    yield "| --- | ---: | ---: | ---: |"
    for r in (r for r in pairs if r["seed"]=="all" and r["panel"]!="all"):
        yield (f'| {r["panel"]} | {r["legal_wide"]}/{r["n"]} | {r["legal_short"]}/{r["n"]} | '
               f'{float(r["delta_pp"]):+.1f} pp |')
    yield ""
    endpoint = max(int(r["age"]) for r in ages)
    ending = [r for r in ages if int(r["age"])==endpoint and r["panel"]=="all"]
    names=("wide","wideShort")
    modes = ("contact","landing_fall","other_fall","timeout","missed_clearance")
    counts={arm:{m:sum(int(r[m]) for r in ending if r["arm"]==arm) for m in modes} for arm in names}
    yield "| Exclusive failure | Wide | WideShort |"
    yield "| --- | ---: | ---: |"
    for mode in modes:
        yield f'| {mode.replace("_"," ")} | {counts[names[0]][mode]} | {counts[names[1]][mode]} |'
    yield ""
    areas=rows(evidence/"areas.csv")
    auc=[100*fmean(float(r["normalized_auc"]) for r in areas if r["arm"]==arm and r["panel"]=="all")
         for arm in names]
    word="met" if summary["advance"] else "missed"
    yield (f"Trapezoidal area under the legal-finish curves was {auc[0]:.1f}% for Wide and {auc[1]:.1f}% "
           f"for WideShort over updates 0–{endpoint}. Applying the original numerical thresholds at the later fixed endpoint "
           f"{word} the screen. The original 384-update decision remains historical.")
    frozen=[r for r in rows(evidence/"frozen.csv") if r["panel"]=="all"]
    labels=", ".join(f'{r["checkpoint"]} {r["legal"]}/{r["n"]}' for r in frozen)
    yield f"Frozen references on the same starts finished as follows. {labels}."
    yield ""
    yield "[Curves](biped-gae/learning.csv) · [Final paired results](biped-gae/final-pairs.csv) · [Receipt manifest](biped-gae/manifest.csv)"
    yield ""


def timing(out):
    a,l=[read(out/f"{kind}-cost.json") for kind in ("a","leap")]
    b=read(out/"biped-gae"/"summary.json")
    b_t=read(out/"biped-gae"/"timing-parity.json")
    d=read(out/"diagnostics-cost.json")
    eval_end=datetime.fromisoformat(b_t["scoring_finished"])-datetime.fromisoformat(b_t["finished"])
    yield "## Measured cost"
    yield ""
    yield "| Workload | New decisions | Repeated training decisions | Fit worker minutes, summed | Fit wall minutes | New replay or judging commands |"
    yield "| --- | ---: | ---: | ---: | ---: | ---: |"
    yield (f'| B | {b_t["new_commands"]:,} | {b_t["repeated_commands"]:,} | {b["worker_seconds"]/60:.1f} | '
           f'{b_t["wall_s"]/60:.1f} | {b["evaluation_commands"]:,} |')
    for label,rec in (("A",a),("Leap",l)):
        seconds=sum(x["worker_seconds"] for x in rec["workers"])
        yield (f'| {label} | {rec["fit_new"]:,} | {rec["fit_repeated"]:,} | {seconds/60:.1f} | '
               f'{rec["fitting_wall"]/60:.1f} | {rec["eval_new"]:,} |')
    yield f'| Frozen diagnostics | 0 | 0 | — | — | {d["commands"]:,} |'
    yield ""
    yield (f'B judging and parity closeout took about {eval_end.total_seconds()/60:.1f} min after fitting '
           f'timestamps, and the registered frozen replay took {d["seconds"]:.1f} s. '
           f'A and Leap including new judging took {a["elapsed"]/60:.1f} and {l["elapsed"]/60:.1f} min, respectively. '
           'Concurrent wall times overlap. Fit worker time includes exact replay of the earlier '
           'segment. Worker times use elapsed process durations with training and its checkpoint writes.')
    yield ""


def write(out):
    sections = [
        ("# Fixed-checkpoint comparisons", "", "Generated from verified development receipts.", ""),
        earth_a(rows(out/"a-learning.csv")), leap(rows(out/"leap-learning.csv")),
        hurdles(out), timing(out),
    ]
    contents = "\n".join(line for section in sections for line in section).rstrip()+"\n"
    with (out/"TABLES.md").open("x") as f:
        f.write(contents)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("evidence",type=Path)
    write(ap.parse_args().evidence)
