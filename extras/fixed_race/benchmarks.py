"""Primary and extended fixed-distance protocols. Existing v1 receipts are read-only."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path
from statistics import median
import subprocess
import time

from archive_store import artifacts
from hpo.design import PACKAGE
from tier1.common import read, save, sha, stamp
from . import courses, lengths
from .report import ci, metric, paired, publish
from .study import (CLOSE, GROUPS, INTAKE, batch, format_job, get, group_name,
                    hpo_roster, score_tuple, shortlist, workload)

NS="fixed-distance-v2"
KEYS={"calibrate":1722000000,"dev":1722100000,"validation":1722200000,
      "independent":1722300000,"sensitivity":1722400000,"demo":1722500000}


def cases(split,specs,offset=0):
    start=KEYS[split]+offset
    rows=[]
    for tier,count in specs:
        rows.extend(dict(key=k,tier=tier) for k in range(start,start+count))
        start+=count
    return rows


def benchmark_cards(v1,extended):
    old=read(v1/"calibration.json")
    return {group_name(g):dict(asdict(r),qualified=True,attempt="calibrate",
                easy=old[group_name(g)].get("easy",False),sections_per_metre="matched")
            for g,r in (lengths.EXTENDED if extended else lengths.PRIMARY).items()}


def roster(v1,hpo):
    registration=read(v1/"registration.json")
    r=dict(registration["historical"],**registration["hpo"])
    if (v1/"historical-supplement.json").exists():
        r.update(read(v1/"historical-supplement.json")["entrants"])
    new,_=hpo_roster(hpo,r)
    r.update(new)
    # Add every available matched checkpoint from active fixed-distance studies
    # using the same adapter as the independent continuation judge.
    for origin in sorted(v1.glob("followups/*"))+([v1/"geometry-pilot"]):
        for p in origin.glob("runs/*/policy-*.json"):
            j=read(p.parent/"job.json")
            a=read(p)
            policy=p.with_suffix(".pt")
            if not policy.is_file():
                continue
            group="running" if j["family"]=="switch" else "hurdles"
            identity=f'{origin.name}-{p.parent.name}-{a["age"]}'
            r[identity]=dict(j["parent"],name=identity,group=f'frozen-{origin.name}',sport=group,
                             weights=str(policy),checksum=a["sha"],activation=j["cfg"]["activation"],
                             residual=group=="running",parent=j["parent"],seed=j["seed"],
                             career=f'{origin.name}-{p.parent.name}',age=a["age"])
    return registration,r


def jobs(root,split,group,ids,r,scenarios,card):
    for i in ids:
        yield format_job(root,split,group,i,r[i],
             [dict(s,repeats=card["repeats"]) for s in scenarios],
             card["line"],card["cap"],card["easy"])


def calibrate(pool,root,workers,cards,r,anchors):
    caseset=cases("calibrate",(("nominal",24),("ordinary",24),("hard",24)))
    tasks=[task for g in GROUPS for task in jobs(root,"calibrate",g,anchors[g],r,caseset,cards[group_name(g)])]
    batch(root,pool,tasks,workers,PACKAGE)
    counts={}
    details={}
    for g in GROUPS:
        label=group_name(g)
        card=cards[label]
        counts[label]={}
        details[label]={}
        for i in anchors[g]:
            rows=get(root,"calibrate",g,i)
            if not rows:
                continue
            tiers={t:[x for x in rows if x["tier"]==t] for t in ("nominal","ordinary","hard")}
            counts[label][i]={t:sum(x["finish"] for x in rs) for t,rs in tiers.items()}
            details[label][i]={t:dict(metric(rs),
                 finishes_beyond_old_cap=sum(bool(x["finish"] and x["time"]>lengths.OLD_RUNNING_CAP[g[0]])
                                             for x in rs) if g[1]=="running" else None,
                 progressing_timeouts=sum(x["failure"]=="progressing_timeout" for x in rs))
                 for t,rs in tiers.items()}
        card["counts"]={str(card["line"]):counts[label]}
    if not (root/"calibration.json").exists():
        save(root/"calibration.json",cards)
        save(root/"timeout-and-distance-validation.json",dict(at=stamp(),results=details))
    return read(root/"calibration.json")


def early(pool,root,workers,cards,r,anchors,controls):
    fast={g:sorted(set(anchors[g])|set(controls[g])) for g in GROUPS}
    for split,specs in (("dev",(("nominal",8),("ordinary",24))),("validation",(("nominal",12),("ordinary",36)))):
        task=[x for g in GROUPS for x in jobs(root,split,g,fast[g],r,cases(split,specs),cards[group_name(g)])]
        batch(root,pool,task,workers,PACKAGE-1800)
    out={}
    for g in GROUPS:
        rows={i:[a for a in get(root,"validation",g,i) if a["tier"]=="ordinary"] for i in fast[g]}
        values={i:score_tuple(rs) for i,rs in rows.items() if rs}
        reference=max((i for i in anchors[g] if i in values),key=values.get,default=None)
        out[group_name(g)]=dict(reference=None if reference is None else r[reference]["name"],
          ranked=[dict(name=r[i]["name"],checkpoint=r[i]["checksum"],score=v,
                       paired=None if reference is None or i==reference else paired(rows[i],rows[reference]))
                  for i,v in sorted(values.items(),key=lambda x:(x[1],x[0]),reverse=True)])
    if all(out[group_name(g)]["ranked"] for g in GROUPS):
        if not (root/"early-validation.json").exists():
            save(root/"early-validation.json",dict(at=stamp(),results=out))
    return fast


def sensitivity(group):
    if group[1]=="running":
        levels={i:[1.,courses.RUN_RANGE[i-1][1],courses.RUN_RANGE[i-1][0],courses.HARD_MIN[i-1],courses.EXTREME[i-1]]
                for i in (1,2,3)}
    else:
        levels={"height":[0,2,4,6],"gap":[0.,.25,.5,1.]}
    return [dict(key=KEYS["sensitivity"]+k,tier="ordinary",factor=f,level=v)
            for f,values in levels.items() for v in values for k in range(24)]+cases(
                "sensitivity",(("nominal",24),("ordinary",24),("hard",24)),offset=200)


def compare_lengths(root,r):
    p=root/"primary"
    e=root/"extended"
    comparisons=[]
    for g in GROUPS:
        name=group_name(g)
        for file in (e/"independent"/name).glob("*.json"):
            other=p/"independent"/name/file.name
            if not other.is_file() or file.name.endswith(".error.json"):
                continue
            a,b=read(other)["rows"],read(file)["rows"]
            if [(x["key"],x["tier"],x["start"]) for x in a] != [(x["key"],x["tier"],x["start"]) for x in b]:
                raise ValueError("Cross-length scenarios do not share the registered poses and tiers")
            for tier in ("nominal","ordinary","hard"):
                paired_rows=[(x,y) for x,y in zip(a,b,strict=True) if x["tier"]==tier]
                aa,bb=map(list,zip(*paired_rows))
                both=[(x,y) for x,y in paired_rows if x["finish"] and y["finish"]]
                finishes=[int(y["finish"])-int(x["finish"]) for x,y in paired_rows]
                speed=[y["distance"]/y["time"]-x["distance"]/x["time"] for x,y in both]
                comparisons.append(dict(event=name,policy=r[file.stem]["name"],tier=tier,
                   primary=metric(aa),extended=metric(bb),both_finish=len(both),
                   finish_change=sum(finishes)/len(finishes), finish_interval=ci(finishes),
                   joint_speed_change=sum(speed)/len(speed) if speed else None,
                   joint_speed_interval=ci(speed),pace_limited=len(speed)<20))
    save(root/"matched-length-comparison.json",dict(at=stamp(),comparisons=comparisons),replace=True)
    import csv
    target=root/"matched-length-comparison.csv"
    temporary=target.with_name(target.name+".tmp")
    if comparisons:
        with temporary.open("w") as file:
            writer=csv.DictWriter(file,fieldnames=list(comparisons[0]))
            writer.writeheader()
            writer.writerows(comparisons)
        temporary.replace(target)


def main(root,v1,hpo,workers):
    root.mkdir(parents=True,exist_ok=True)
    old,r=roster(v1,hpo)
    p,e=root/"primary",root/"extended"
    registration=root/"registration.json"
    if not registration.exists():
        save(registration,dict(at=stamp(),revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
             previous_registration=sha(v1/"registration.json"),keys=KEYS,roster=r,anchors=old["anchors"],
             primary=benchmark_cards(v1,False),extended=benchmark_cards(v1,True)))
    reg=read(registration)
    r=reg["roster"]
    anchors={g:reg["anchors"][group_name(g)] for g in GROUPS}
    for profile,folder in (("primary",p),("extended",e)):
        if not (folder/"registration.json").exists():
            # The historical-key lookup is needed by the adaptive gate.
            save(folder/"registration.json",dict(benchmark=profile,source_sha=sha(registration),historical=r))
    v1_seal=read(v1/"shortlist.json")["entrants"]
    controls={g:sorted(set(v1_seal[group_name(g)])&set(r)) for g in GROUPS}
    for i,row in r.items():
        if row["group"].startswith("frozen-"):
            group=row["body"],row["sport"]
            controls[group].append(i)
    test=cases("independent",(("ordinary",128),("nominal",32),("hard",64)))
    with ProcessPoolExecutor(workers,mp_context=get_context("spawn")) as pool:
        primary=calibrate(pool,p,workers,reg["primary"],r,anchors)
        fast=early(pool,p,workers,primary,r,anchors,controls)
        # Reassess all old finalists first. Broader research records still remain
        # eligible via their matched age grids, without opening the new test panel.
        workload_ids={g:sorted(set(fast[g])|set(workload(g,r,anchors,{g:controls[g]}))) for g in GROUPS}
        batch(p,pool,[job for g in GROUPS for job in jobs(p,"dev",g,workload_ids[g],r,
            cases("dev",(("nominal",8),("ordinary",24))),primary[group_name(g)])],workers,INTAKE)
        validation={g:shortlist(p,"dev",g,workload_ids[g],r,anchors[g]) for g in GROUPS}
        batch(p,pool,[job for g in GROUPS for job in jobs(p,"validation",g,validation[g],r,
             cases("validation",(("nominal",12),("ordinary",36))),primary[group_name(g)])],workers,PACKAGE-1800)
        if not (root/"shortlist.json").exists():
            final={g:shortlist(p,"validation",g,validation[g],r,anchors[g]) for g in GROUPS}
            extended={}
            for g,ids in final.items():
                observed=[(score_tuple(get(p,"validation",g,i)),i) for i in ids]
                observed=[(score,i) for score,i in observed if score is not None]
                top={max(observed,key=lambda x:(x[0][axis],x[0][0]))[1] for axis in (0,2)} if observed else set()
                strong=[x for x in observed if x[0][0]>=.60]
                if strong:
                    top.add(max(strong,key=lambda x:x[0][1])[1])
                extended[g]=sorted(top|set(anchors[g][:1])|{i for i in ids if i in anchors[g] and
                                    r[i]["name"] in ("Switch","Flux","Spring","horizon/wide/1536","cat-running 67112-T8","sprint/pace/896")})
            save(root/"shortlist.json",dict(at=stamp(),source=sha(registration),
                 primary={group_name(g):i for g,i in final.items()},extended={group_name(g):i for g,i in extended.items()}))
        seal=read(root/"shortlist.json")
        final={g:sorted(set(seal["primary"][group_name(g)])|set(seal["extended"][group_name(g)])) for g in GROUPS}
        long={g:seal["extended"][group_name(g)] for g in GROUPS}
        batch(p,pool,[job for g in GROUPS for job in jobs(p,"independent",g,final[g],r,test,primary[group_name(g)])],workers,PACKAGE)
        publish(p,r,primary,mode="initial")
        extended=calibrate(pool,e,workers,reg["extended"],r,anchors)
        batch(e,pool,[job for g in GROUPS for job in jobs(e,"independent",g,long[g],r,test,extended[group_name(g)])],workers,CLOSE-1800)
        publish(e,r,extended,mode="initial")
        compare_lengths(root,r)
        for folder,cards in ((p,primary),(e,extended)):
            demos={g:long[g][:3] for g in GROUPS}
            batch(folder,pool,[job for g in GROUPS for job in jobs(folder,"demo",g,demos[g],r,
                  [dict(x,trace=True) for x in cases("demo",(("ordinary",2),("hard",1)))],cards[group_name(g)])],
                  workers,CLOSE-900)
            batch(folder,pool,[job for g in GROUPS for job in jobs(folder,"sensitivity",g,demos[g],r,
                  sensitivity(g),cards[group_name(g)])],workers,CLOSE-300)
            publish(folder,r,cards,mode="supplement")
        # Add depth of coverage only after both frontiers and paired sweeps have evidence.
        batch(e,pool,[job for g in GROUPS for job in jobs(e,"independent",g,
              sorted(set(final[g])-set(long[g])),r,test,extended[group_name(g)])],workers,CLOSE-300)
        publish(e,r,extended,mode="expanded")
        compare_lengths(root,r)


def snapshot(root):
    reg=read(root/"registration.json")
    for profile in ("primary","extended"):
        folder=root/profile
        if (folder/"calibration.json").exists():
            publish(folder,reg["roster"],read(folder/"calibration.json"),mode="main")
    compare_lengths(root,reg["roster"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--v1",type=Path)
    parser.add_argument("--hpo",type=Path)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--snapshot",action="store_true")
    args=parser.parse_args()
    path=artifacts(NS)
    if args.snapshot:
        snapshot(path)
    else:
        main(path,args.v1,args.hpo,args.workers)
