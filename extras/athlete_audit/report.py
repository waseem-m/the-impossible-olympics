"""Audit matched receipts, freeze shortlist and export compact analysis."""
import argparse
from collections import Counter
import csv
import gzip
import io
from pathlib import Path
from statistics import fmean

import numpy as np

from athlete_audit.benchmark import OUTCOMES, PANELS, put, read


def receipt(folder, mode, allow_partial=False):
    lock = read(folder/"registration.json")
    results, costs, errors, fingerprints = {}, {}, {}, {}
    if mode == "confirm":
        selection=read(folder/"confirmation.json")
        expected=set(selection["entries"])
        lock["records"]=selection["records"]
    elif mode == "screen":
        expected=set(range(len(lock["records"])))
    else:
        raise ValueError(mode)
    n_main=len(lock["records"])
    if mode=="screen":
        extra=read(folder/"historical-supplement-registration.json")
        expected.update(n_main+j for j in range(len(extra["records"])) if j not in extra["already_present"])
        lock["records"].extend(extra["records"])
        fix=folder/"supplement-corrections"
        corrections=read(fix/"registration.json") if (fix/"registration.json").is_file() else {}
        for index,r in corrections.items():
            lock["records"][n_main+int(index)]=r
    for i in sorted(expected):
        p=(folder/"supplement"/f"{i-n_main:04}.json"
           if mode=="screen" and i>=n_main else folder/mode/f"{i:04}.json")
        if mode=="screen":
            if i>=n_main and str(i-n_main) in corrections:
                p=fix/f"{i-n_main:04}.json"
            elif i<n_main and (folder/"screen-corrections"/f"{i:04}.json").is_file():
                p=folder/"screen-corrections"/f"{i:04}.json"
        if not p.is_file():
            if allow_partial:
                continue
            raise FileNotFoundError((mode, i))
        r=lock["records"][i]
        v=read(p)
        if "error" in v:
            errors[i] = v["error"].splitlines()[-1]
            continue
        data={}
        for row in v["rows"]:
            ea,k=row["event"],row["key"]
            f=(r["body"],row["sport"],ea,k)
            identity=(row["start"],row["physics"],row.get("onset"),tuple(row.get("plan",())))
            assert fingerprints.setdefault(f,identity)==identity,f
            assert k not in data.setdefault(ea,{}),(i,ea,k)
            data[ea][k]=row
        events = (OUTCOMES+PANELS if mode=="confirm" else
                  tuple(lock["protocol"]["exploration_events"]+lock["protocol"]["exploration_panels"]))
        keys = lock["confirm"] if mode=="confirm" else lock["discovery"]
        assert set(events)==set(data) and all(set(data[e])==set(keys) for e in data),(i,mode)
        results[i] = data
        costs[i] = v["seconds"],sum(x["commands"] for x in v["rows"])
    return lock["records"],results,costs,errors


def average(events,names,metric):
    return fmean(r[metric] for name in names for r in events[name].values())


def ranks(records, results, names, metric, body):
    members = [i for i in results if records[i]["body"]==body]
    def order(i):
        primary=-average(results[i],names,metric)
        if metric != "legal":
            return primary, i
        finish=[r["time"] for ev in names for r in results[i][ev].values() if r["legal"]]
        time=fmean(finish) if finish else float("inf")
        return primary, time, -average(results[i],names,"prefix"), i
    return sorted(members,key=order)


def anchors(records, *, core_only=False):
    names = {"Leap","Spring","Tempo","Stride","Switch","Orbit","Glide","Relay","Flux",
             "Vault","Gauge","Blitz","Historical Atlas","Historical Jolt","horizon/fast/256",
             "allowance/room0/1664","Cat SD1 early","Cat SD1 late"}
    all_entries=set()
    for i,r in enumerate(records):
        if not core_only and {r["name"],*(u["name"] for u in r.get("aliases", ()))} & names:
            all_entries.add(i)
    # Fixed comparison representatives do not depend on screen performance.
    for i,r in enumerate(records):
        labels={r["name"],*(u["name"] for u in r.get("aliases", ()))}
        fixed={"Cat "+f"earth-{seed} T1" for seed in (101,67112,67129)}
        fixed|={f"{body}-running {seed}-{arm}" for body, seeds in
                 (("cat",(101,67112,67129)),("biped",(86201,86202,86203)))
                 for seed in seeds for arm in ("T1","T5","T6")}
        if labels & fixed:
            all_entries.add(i)
    return all_entries


def shortlist(folder):
    records,results,_,errors=receipt(folder,"screen")
    chosen=set()
    criteria={}
    for body in ("cat","biped"):
        for label,events,metric in (("Earth",("earth",),"metres"),
                ("Medley",("moon_ice",),"metres"),
                ("familiar",("ordinary",),"legal"),
                ("combined shift",("both",),"legal")):
            already=set()
            selected=[]
            for i in ranks(records,results,events,metric,body):
                # Distinct motor actors. Top checkpoints of the same family
                # may qualify, but exact duplicate file hashes cannot fill a slot.
                digest=records[i]["checksum"]
                if digest in already:
                    continue
                already.add(digest)
                selected.append(i)
                if len(selected)==3:
                    break
            criteria[body+" "+label]=selected
            chosen.update(selected)
    chosen.update(i for i in anchors(records) if i in results)
    put(folder/"confirmation.json",dict(entries=sorted(chosen),records=records,selection=criteria,screen_errors=errors))
    print("Locked",len(chosen),"confirmation entrants",flush=True)


def display(records,r,c,mode):
    print(mode,"completed",len(r),"cases",
          sum(sum(len(rows) for rows in v.values()) for v in r.values()),
          "commands",sum(x[1] for x in c.values()),"worker seconds",round(sum(x[0] for x in c.values()),1))
    for body in ("cat","biped"):
        tasks = (("earth",),("moon_ice",),("ordinary",),("both",))
        if mode=="confirm":
            tasks += (OUTCOMES[4:],PANELS)
        for ev in tasks:
            metric = "legal" if ev[0] in PANELS else "metres"
            print(body, "+".join(ev))
            for i in ranks(records,r,ev,metric,body)[:7]:
                print(i,records[i]["name"],round(average(r[i],ev,metric),3))


def registry(folder, target):
    records, results, _, errors = receipt(folder,"screen")
    base = read(folder/"registration.json")
    with (target/"entrants.csv").open("x",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(("id","name","body","group","source","checkpoint_sha256","view",
                         "schema","recorded_decisions","aliases","result"))
        for i,r in enumerate(records):
            if i not in results and i not in errors:
                continue   # Supplement alias resolved against the main intake.
            writer.writerow((i,r["name"],r["body"],r["group"],r["source"],r["checksum"],
                             r["view"],r["schema"],r["lifetime"],
                             "; ".join(x["name"] for x in r.get("aliases", ())),
                             "scored" if i in results else "runtime rejection"))
    with (target/"source-exclusions.csv").open("x",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(("entrant","reason","source"))
        writer.writerows(base["excluded"])


def write_exports(folder, target, mode):
    records,results,costs,errors=receipt(folder,mode)
    display(records,results,costs,mode)
    print("Excluded at runtime",len(errors),dict(Counter(errors.values())))
    target.mkdir(exist_ok=True)
    common=["id","name","body","group","source","checkpoint_sha256","decisions","aliases"]
    flags=["sport","event","key","start","physics","trace","commands","time","metres","survive","credited","inverted",
           "reached","restored","response","recovery","legal","prefix","fall","hit","timeout","reason"]
    with (target/(mode+"-leaderboard.csv")).open("x",newline="") as f:
        summary=csv.writer(f)
        summary.writerow(common+["event","starts","metres","survival","legal","mean_prefix","legal_time","reached_change_fraction","mean_recovery_m",
                                 "mean_upright_credited_m","mean_inverted_s","falls","contact_failures","timeouts"])
        for i,events in results.items():
            r=records[i]
            front=[i, r["name"],r["body"],r["group"],r["source"],r["checksum"],r["lifetime"],
                   "; ".join(x["name"] for x in r.get("aliases", ()))]
            aggregates = {}
            if mode=="confirm":
                for label,names in (("changing-five",OUTCOMES[4:]),("all-running",OUTCOMES),
                                    ("altered-static",OUTCOMES[1:4]),("all-hurdles",PANELS)):
                    aggregates[label] = {(ev,k):r for ev in names for k,r in events[ev].items()}
            else:
                aggregates["screen-hurdles"]={(ev,k):r for ev in ("ordinary","both") for k,r in events[ev].items()}
            for ev,rows in sorted({**events,**aggregates}.items()):
                obs=list(rows.values())
                running=obs[0]["sport"]=="running"
                times=[o["time"] for o in obs if o.get("legal")]
                vals=[fmean(o["metres"] for o in obs)]
                vals+=([fmean(o["survive"] for o in obs), "", "", "",
                        fmean(o["reached"] for o in obs) if ev in OUTCOMES[4:] else "",
                        fmean(o["recovery"] for o in obs) if ev in OUTCOMES[4:] else ""]
                       if running else ["",sum(o["legal"] for o in obs),fmean(o["prefix"] for o in obs),
                                        fmean(times) if times else "", "", ""])
                if running:
                    extras=[fmean(o["credited"] for o in obs),fmean(o["inverted"] for o in obs),
                            sum(1-o["survive"] for o in obs),"",""]
                else:
                    extras=["","",sum(o["fall"] for o in obs),sum(o["hit"] for o in obs),
                            sum(o["timeout"] for o in obs)]
                summary.writerow(front+[ev,len(obs)]+vals+extras)
    trial_dir=folder/"score-exports"
    trial_dir.mkdir(exist_ok=True)
    with (trial_dir/(mode+"-trials.csv.gz")).open("xb") as out:
        with gzip.GzipFile(fileobj=out,mode="wb",mtime=0,filename="") as zipped:
            with io.TextIOWrapper(zipped,newline="") as f:
                csv.writer(f).writerow(["id","body"]+flags)
                writer=csv.writer(f)
                for i,events in results.items():
                    for ev,rows in sorted(events.items()):
                        for _,r in sorted(rows.items()):
                            writer.writerow([i,records[i]["body"]]+[r.get(x,"") for x in flags])
    # Include rejection reason without raw absolute archive paths.
    if mode == "screen":
        registry(folder, target)
    else:
        lock=read(folder/"confirmation.json")
        with (target/"confirmation-selection.csv").open("x",newline="") as f:
            w=csv.writer(f)
            w.writerow(["id","body","name","selected_by"])
            for i in lock["entries"]:
                criteria=[label for label,ids in lock["selection"].items() if i in ids]
                if i in anchors(lock["records"]):
                    criteria.append("fixed comparison")
                w.writerow([i,records[i]["body"],records[i]["name"],"; ".join(criteria)])
    with (target/(mode+"-excluded.csv")).open("x",newline="") as f:
        w=csv.writer(f)
        w.writerow(["id","entrant","reason"])
        for i,error in sorted(errors.items()):
            w.writerow([i,records[i]["name"],error])


def paired(base, candidate, metric):
    assert list(sorted(base))==list(sorted(candidate))
    diffs=np.array([candidate[k][metric]-base[k][metric] for k in sorted(base)])
    samples=np.random.default_rng(20261223).choice(diffs,(10000,len(diffs))).mean(axis=1)
    return diffs.mean(),np.quantile(samples,(.025,.975)).tolist()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("command", choices=("shortlist","screen","confirm"))
    p.add_argument("--export",type=Path)
    p.add_argument("--partial",action="store_true", help="Status only")
    a=p.parse_args()
    if a.command=="shortlist":
        shortlist(a.folder)
    elif a.export:
        write_exports(a.folder,a.export,a.command)
    else:
        records,result,costs,errors=receipt(a.folder,a.command,a.partial)
        display(records,result,costs,a.command)
        print("Excluded",errors)
