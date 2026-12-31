"""Resumable, registered evaluation of frozen policies. No fitting or legacy bank access."""
import argparse
import csv
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import hashlib
import os
from multiprocessing import get_context
from pathlib import Path
from shutil import disk_usage
import subprocess
import time
import traceback

import numpy as np
import torch

from archive_store import artifacts, workspace
from athlete_audit.benchmark import ROOT
from hpo.design import FLOORS, PACKAGE, TZ
from tier1.common import read, save, sha, stamp
from . import courses, lengths, sim

GROUPS = tuple((body,sport) for body in ("biped","cat") for sport in ("running","hurdles"))
ANCHORS = {
    ("biped","running"): ("Switch","Flux","Glide","Leap","balance/steady/1920","memory.progressive.4114@384","193202-direct@300"),
    ("cat","running"): ("cat-running 67112-T8","cat-running 67112-random","cat-running 67112-T6",
                        "Cat earth-67129 T1","Cat earth-67112 T1","matchedcat/flat0/1280","Blitz"),
    ("biped","hurdles"): ("Spring","horizon/wide/1536","biped-living 74111-ordinary",
                          "memory.direct.4114@384","memory.progressive.4114@384","memory.coach.4114@384"),
    ("cat","hurdles"): ("sprint/pace/896","finish/usual/1024","finish/seven/1024","cat-sd1 75204-copy","Vault"),
}
INTAKE = datetime(2026,12,26,18,tzinfo=TZ).timestamp()
CLOSE = datetime(2026,12,31,8,30,tzinfo=TZ).timestamp()


def token(obj):
    import json
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def group_name(group):
    return "-".join(group)


def load_roster():
    origin=workspace()/"artifacts/athlete-audit-v1/registration.json"
    raw=read(origin)["records"]
    found={}
    reports={}
    missing=[]
    for record in raw:
        if not (ROOT/record["path"]).is_file():
            missing.append(dict(name=record["name"],reason="checkpoint unavailable"))
            continue
        ident=token({k:record[k] for k in ("body","checksum","view","recipe","schema")})
        found.setdefault(ident,record)
        for alias in [record,*record.get("aliases",[])]:
            reports[alias["name"]]=ident
    checkpoints = Path(__file__).resolve().parents[2]/"docs/plans/overnight-evidence/checkpoints.csv"
    with checkpoints.open() as source:
        for checkpoint in csv.DictReader(source):
            if checkpoint["job"]!="193202-direct" or int(checkpoint["age"]) not in (75,150,300):
                continue
            path=Path(checkpoint["path"])
            if not path.is_file():
                continue
            age=int(checkpoint["age"])
            name=f"193202-direct@{age}"
            ident=checkpoint["sha256"]
            found[ident]=dict(name=name,group="post-tier1-earth",body="biped",view="",schema="tier1",
                              path=str(path),recipe={},checksum=ident,career="193202-direct",age=age,
                              sport="running")
            reports[name]=ident
    return found,reports,missing,sha(origin)


def hpo_roster(source, frozen):
    """Read immutable milestone sidecars only. Skip unfinished or incompatible artifacts."""
    if source is None or not (source/"registration.json").exists():
        return {},{}
    registration=read(source/"registration.json")
    found={}
    nominated=defaultdict(list)
    mapping={"switch":"running","running":"running","wide":"hurdles","hurdle":"hurdles"}
    for job_file in sorted((source/"runs").glob("*/job.json")):
        job=read(job_file)
        family=job["family"]
        if family not in mapping:
            continue
        for p in sorted(job_file.parent.glob("policy-*.json")):
            weights=p.with_suffix(".pt")
            if not weights.is_file():
                continue
            info=read(p)
            key=info["sha"]
            parent=job.get("parent")
            base=parent or dict(body="biped",view="academy" if family=="hurdle" else "",
                                recipe={},schema="standard" if family=="hurdle" else "tier1")
            row=dict(base,name=f'{job_file.parent.name}@{info["age"]}',group=f'hpo-{family}',
                     weights=str(weights),checksum=key,activation=job["cfg"]["activation"],
                     residual=family=="switch",parent=parent,career=job_file.parent.name,
                     age=info["age"],sport=mapping[family],seed=job["seed"],method=job["method"])
            found[token([key,family,parent and parent["checksum"]])]=row
    for seal in (source/"athletes").glob("*/seal.json"):
        s=read(seal)
        for request in s["participants"][:2]:
            if request["weights"]:
                nominated["biped",mapping[request["family"]]].extend(
                    i for i,r in found.items() if r["checksum"]==request["sha"])
    return found,nominated


def safe_resources(root):
    available = next(int(line.split()[1])*1024 for line in Path("/proc/meminfo").read_text().splitlines()
                     if line.startswith("MemAvailable:"))
    values=[]
    for sensor in Path("/sys/class/thermal").glob("thermal_zone*/temp"):
        try:
            values.append(int(sensor.read_text()) / 1000)
        except (ValueError,OSError):
            pass
    return (disk_usage("/").free>=FLOORS[0] and disk_usage(root).free>=FLOORS[1]+512*2**20
            and available>=8*2**30 and max(values,default=0)<91)


def cases(split, specs, offset=0):
    result=[]
    n=offset
    for tier,count in specs:
        result.extend(dict(key=courses.SEEDS[split]+k,tier=tier) for k in range(n,n+count))
        n+=count
    return result


def execute(job):
    path,record,sport,scenarios,distance,cap,easy=job
    if path.exists():
        return
    torch.set_num_threads(1)
    started=time.monotonic()
    try:
        act=sim.load(record)
        rows=[]
        for scenario in scenarios:
            key,tier=scenario["key"],scenario["tier"]
            factor,level=scenario.get("factor"),scenario.get("level")
            repeats=scenario.get("repeats",1)
            if sport=="running":
                row=sim.run(record,act,key,lengths.running(key,tier,easy,factor,level,repeats),
                            distance,cap,scenario.get("trace",False))
            else:
                row=sim.jump(record,act,key,lengths.hurdles(key,record["body"],tier,easy,factor,level,repeats),
                             cap,scenario.get("trace",False),line=distance)
            rows.append(dict(row,**scenario))
        save(path,dict(rows=rows,worker_seconds=time.monotonic()-started,at=stamp()))
    except Exception:
        save(path.with_suffix(".error.json"),dict(error=traceback.format_exc(),at=stamp()),replace=True)


def format_job(root,split,group,ident,record,scenarios,distance,cap,easy=False,tag=""):
    path=root/split/group_name(group)/(ident+tag+".json")
    return (path,record,group[1],scenarios,distance,cap,easy)


def batch(root, pool, jobs, workers, stop=CLOSE):
    def eligible(job):
        path,record,*_=job
        error=path.with_suffix(".error.json")
        if path.exists():
            return False
        # Preserve the original adapter failure and retry the corrected receipt once.
        if record["group"]=="post-tier1-earth" and error.is_file():
            old=path.with_suffix(".legacy-adapter-error.json")
            if not old.is_file() and "mat1 and mat2 shapes" in read(error)["error"]:
                error.rename(old)
        return not error.exists()
    pending=deque(j for j in jobs if eligible(j))
    active=set()
    plan=getattr(pool,"plan",lambda _:None)
    while time.time()<stop:
        limit=workers
        control=os.environ.get("OLYMPICS_EVAL_LIMIT_FILE")
        if control and Path(control).is_file():
            limit=min(workers,max(1,int(Path(control).read_text())))
        ready=safe_resources(root)
        plan(min(limit,len(pending)+len(active)) if ready else len(active))
        if ready:
            while len(active)<limit:
                if not pending:
                    break
                active.add(pool.submit(execute,pending.popleft()))
        if not active:
            if safe_resources(root):
                return True
            time.sleep(60)
            continue
        done=next(as_completed(active))
        done.result()
        active.remove(done)
    for task in as_completed(active):
        task.result()
    plan(0)
    return False


def get(root,split,group,ident,tag=""):
    p=root/split/group_name(group)/(ident+tag+".json")
    return read(p)["rows"] if p.is_file() else []


def calibrated(root,pool,workers,roster,anchors):
    if (root/"calibration.json").exists():
        return read(root/"calibration.json")
    result={}
    for group in GROUPS:
        body,sport=group
        run=sport=="running"
        caps=courses.RUN_CAPS if run else courses.HURDLE_CAPS[body]
        distances=courses.DISTANCES[body] if run else (courses.HURDLE_LINE[body],)
        for attempt in ("calibrate","recalibrate"):
            scenarios=cases(attempt,(("nominal",24),("ordinary",24),("hard",24)))
            batch(root,pool,[format_job(root,attempt,group,i,roster[i],scenarios,d,caps[-1],
                                       easy=attempt=="recalibrate",tag=f"-{d}")
                             for d in distances for i in anchors[group]],workers)
            results={}
            for d in distances:
                anchor_results={}
                for i in anchors[group]:
                    rows=get(root,attempt,group,i,f"-{d}")
                    if not rows:
                        continue
                    anchor_results[i]={tier:sum(r["finish"] for r in rows if r["tier"]==tier)
                                       for tier in ("nominal","ordinary","hard")}
                results[d]=anchor_results
            admissible=[d for d,rs in results.items() if sum(r["nominal"]>=22 for r in rs.values())>=3
                        and sum(r["ordinary"]>=18 for r in rs.values())>=2]
            if admissible or not run:
                break
        # An uncalibrated running bracket may be reported, but cannot open its test.
        qualified=bool(admissible) or not run
        if not qualified:
            result[group_name(group)]={"qualified":False,"attempt":attempt,"counts":results}
            continue
        line=max(admissible) if admissible else distances[0]
        eligible=[i for i,r in results[line].items() if r["ordinary"]>=18 or r["nominal"]>=22]
        timeout=caps[-1]
        for cap in caps:
            if all(sum(r["finish"] and r["time"]>cap for r in get(root,attempt,group,i,f"-{line}")
                       if r["tier"]=="ordinary")<=1 for i in eligible):
                timeout=cap
                break
        print(f"{group_name(group)} calibrated at {line} m, {timeout} s", flush=True)
        result[group_name(group)]=dict(qualified=True,line=line,cap=timeout,easy=attempt=="recalibrate",
                                      attempt=attempt,counts=results,ordinary_anchor_count=len(eligible))
    save(root/"calibration.json",result)
    return result


def score_tuple(rows):
    rows=[r for r in rows if r["tier"]=="ordinary"]
    winners=[r for r in rows if r["finish"]]
    if not rows:
        return None
    return (len(winners)/len(rows),np.mean([r["distance"]/r["time"] for r in winners]) if winners else 0.,
            np.mean([min(1.,r["metres"]/r["distance"]) for r in rows]))


def shortlist(root,split,group,ids,roster,anchors):
    groups=defaultdict(list)
    for i in sorted(set(ids)):
        value=score_tuple(get(root,split,group,i))
        if value is not None:
            groups[roster[i]["group"]].append((value,i))
    elected=set(anchors)
    for rows in groups.values():
        for axis in range(3):
            valid=[r for r in rows if axis!=1 or r[0][0]>=.5]
            if valid:
                elected.add(max(valid,key=lambda r:(r[0][axis],r[0][0],r[1]))[1])
        if split=="dev":
            by_career=defaultdict(list)
            for r in rows:
                career=roster[r[1]].get("career")
                if career is not None:
                    by_career[career].append(r)
            for career,marks in by_career.items():
                marks.sort(key=lambda r:roster[r[1]]["age"])
                best=max(marks,key=lambda r:r[0])
                if len(marks)>1 and best!=marks[-1]:
                    elected.update((best[1],marks[-1][1]))
    if split=="validation":
        by_career=defaultdict(list)
        for i in elected:
            row=score_tuple(get(root,split,group,i))
            if row is not None:
                by_career[roster[i].get("career",i)].append((row,i))
        elected={max(rows)[1] for rows in by_career.values()}
    return sorted(elected)


def workload(group,roster,anchors,supplements):
    body,sport=group
    planned=set(anchors[group])|set(supplements.get(group,()))
    remaining=defaultdict(list)
    for i,r in roster.items():
        if r["body"]==body and r.get("sport",sport)==sport:
            remaining[r["group"]].append(i)
    # Prioritize recorded nominee careers and their complete scored age grids.
    careers={roster[i].get("career") for i in planned if roster[i].get("career")}
    for rows in remaining.values():
        planned.update(i for i in rows if roster[i].get("career") in careers)
        # A fixed, deterministic screen across archived families. Unscored inventory is retained.
        historical=[i for i in rows if not roster[i].get("career")]
        def practice(i):
            value=roster[i].get("lifetime")
            return int(value) if str(value).isdigit() else 0
        planned.update(sorted(historical,key=lambda i:(-practice(i),i))[:8])
        if not historical:
            by_career=defaultdict(list)
            for i in rows:
                by_career[roster[i]["career"]].append(i)
            for career in sorted(by_career)[:4]:
                planned.update(by_career[career])
    return sorted(planned)


def main(root,workers,hpo):
    root.mkdir(parents=True,exist_ok=True)
    roster,aliases,missing,origin=load_roster()
    anchors={g:sorted(set(aliases[n] for n in ANCHORS[g] if n in aliases)) for g in GROUPS}
    registration=root/"registration.json"
    if not registration.exists():
        initial,supplements=hpo_roster(hpo,roster)
        save(registration,dict(revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
             created=stamp(),seed_namespaces=courses.SEEDS,anchors={group_name(g):i for g,i in anchors.items()},
             source_registration=origin,missing=missing,historical=roster,hpo=initial,
             hpo_nominees={group_name(g):i for g,i in supplements.items()},main=PACKAGE,cutoff=CLOSE))
    registration_data=read(registration)
    supplemental_path=root/"historical-supplement.json"
    if not supplemental_path.exists():
        extra={i:r for i,r in roster.items() if r["group"]=="post-tier1-earth"
               and i not in registration_data["historical"]}
        save(supplemental_path,dict(registration_sha=sha(registration),entrants=extra))
    roster=dict(registration_data["historical"],**registration_data["hpo"],
                **read(supplemental_path)["entrants"])
    anchors={g:registration_data["anchors"][group_name(g)] for g in GROUPS}
    supplements={g:registration_data["hpo_nominees"].get(group_name(g),[]) for g in GROUPS}
    supplements["biped","running"] = sorted(set(supplements["biped","running"]) |
        {i for i,r in roster.items() if r["group"]=="post-tier1-earth" and r.get("age")==300})
    with ProcessPoolExecutor(workers,mp_context=get_context("spawn")) as pool:
        calibration=calibrated(root,pool,workers,roster,anchors)
        admitted=[g for g in GROUPS if calibration[group_name(g)]["qualified"]]
        if not admitted:
            return
        def jobs(split,assignments,scenarios,tag=""):
            for group in admitted:
                c=calibration[group_name(group)]
                case_list=scenarios[group] if isinstance(scenarios,dict) else scenarios
                for i in assignments[group]:
                    yield format_job(root,split,group,i,roster[i],case_list,c["line"],c["cap"],c["easy"],tag)
        screen=cases("dev",(("nominal",8),("ordinary",24)))
        fast={g:sorted(set(anchors[g])|set(supplements.get(g,()))) for g in admitted}
        validate=cases("validation",(("nominal",12),("ordinary",36)))
        batch(root,pool,jobs("dev",fast,screen),workers,INTAKE)
        batch(root,pool,jobs("validation",fast,validate),workers,PACKAGE-1800)
        from .report import paired
        early={}
        for g in admitted:
            rows={i:[r for r in get(root,"validation",g,i) if r["tier"]=="ordinary"] for i in fast[g]}
            names={i:roster[i]["name"] for i in fast[g]}
            reference=[i for i in anchors[g] if rows[i]]
            ranked=sorted((score_tuple(rows[i]),i) for i in fast[g] if rows[i])
            ref=max(reference,key=lambda i:score_tuple(rows[i])) if reference else None
            early[group_name(g)]=dict(reference=names.get(ref),ranked=[
                dict(name=names[i],score=stats,checkpoint=roster[i]["checksum"],
                     paired=paired(rows[i],rows[ref]) if ref is not None and i!=ref else None)
                for stats,i in reversed(ranked)])
        save(root/"early-validation.json",dict(at=stamp(),results=early),replace=True)
        workloads={g:workload(g,roster,anchors,supplements) for g in admitted}
        batch(root,pool,jobs("dev",workloads,screen),workers,INTAKE)
        finalists={g:shortlist(root,"dev",g,workloads[g],roster,anchors[g]) for g in admitted}
        batch(root,pool,jobs("validation",finalists,validate),workers,PACKAGE-1800)
        seal=root/"shortlist.json"
        if not seal.exists():
            qualified={g:shortlist(root,"validation",g,finalists[g],roster,anchors[g]) for g in admitted}
            save(seal,dict(at=stamp(),registration_sha=sha(registration),calibration_sha=sha(root/"calibration.json"),
                           entrants={group_name(g):i for g,i in qualified.items()}))
        qualified={g:read(seal)["entrants"][group_name(g)] for g in admitted}
        independent=cases("independent",(("ordinary",128),("nominal",32),("hard",64)))
        from .report import publish
        batch(root,pool,jobs("independent",qualified,independent),workers,PACKAGE)
        publish(root,roster,calibration,mode="main" if time.time()>=PACKAGE else "initial")
        demo=cases("demo",(("nominal",1),("ordinary",2),("hard",1)))
        demos={g:qualified[g][:3] for g in admitted}
        batch(root,pool,jobs("demo",demos,[dict(s,trace=True) for s in demo]),workers)
        sens={}
        for group in admitted:
            if group[1]=="running":
                levels={i:[1.,courses.RUN_RANGE[i-1][1],courses.RUN_RANGE[i-1][0],courses.HARD_MIN[i-1],courses.EXTREME[i-1]]
                        for i in (1,2,3)}
            else:
                levels={"height":[0,2,4,6],"gap":[0.,.25,.5,1.]}
            k=courses.SEEDS["sensitivity"]
            sens[group]=[dict(key=k+n,tier="ordinary",factor=f,level=v) for f,vs in levels.items()
                         for v in vs for n in range(24)]
            sens[group]+=cases("sensitivity",(("nominal",24),("ordinary",24),("hard",24)),offset=200)
        batch(root,pool,jobs("sensitivity",demos,sens),workers)
        publish(root,roster,calibration,mode="supplement")
        if time.time()<PACKAGE:
            # The user timer can collect fresh local status without keeping the service alive.
            print("Initial and supplement reports are available; main snapshot is scheduled.",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=16)
    parser.add_argument("--hpo",type=Path)
    parser.add_argument("--namespace",default="fixed-distance-v1")
    parser.add_argument("--main-snapshot",action="store_true")
    args=parser.parse_args()
    destination=artifacts(args.namespace)
    if args.main_snapshot:
        from .report import publish
        reg=read(destination/"registration.json")
        supplement=read(destination/"historical-supplement.json")["entrants"]
        publish(destination, dict(reg["historical"],**reg["hpo"],**supplement),
                read(destination/"calibration.json"),mode="main")
    else:
        main(destination,args.workers,args.hpo)
