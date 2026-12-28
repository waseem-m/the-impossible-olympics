"""Counted post-panel verification, retrospective B scoring and private reports."""
from pathlib import Path
from datetime import datetime
from functools import lru_cache
import os
import sqlite3
import sys
import tempfile
import time

if __name__=="__main__" and not __package__:
    if sys.path and Path(sys.path[0]).resolve()==Path(__file__).resolve().parent:
        sys.path.pop(0)
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    __package__="presentation_evidence"

from . import endpoint as ep, endpoint_control as ec, endpoint_data as inputs
from . import endpoint_ledger as ledger, freeze, handover, leases, scoring, summary
from .safety import Hold, data, digest, encode, require, sha


def review_panel(workspace,check):
    """Expensive readback takes one slot, outside the dispatcher's admission lock."""
    base=leases.directory(workspace).parent
    check()
    seal=scoring.REGISTRATION
    stamp=data(base/"status.json")
    drained=data(base/"execution-v2"/ep.PANEL)
    if stamp["at"]<drained["at"] or stamp["blocks"].get("supplementary")!=12:
        raise ledger.SchedulingHold("Waiting for full dashboard")
    require(stamp["at"]<=stamp["verified_at"]<=time.time(),"Invalid dashboard timestamp")
    require(scoring.verify(workspace)["registration"]==seal,"Panel changed")
    check()
    cards=summary.collect(workspace,seal)
    require(len(cards)==12,"Incomplete verified comparisons")
    spec=data(base/"supplement/registration.json")
    for card in cards:
        card.update(supplement=True,version=f"{spec['protocol']} · {spec['revision']}")
    # The timer replaces the document, page and status in that order. Even a
    # whole refresh between two checks is a yield, not a damaged publication.
    check()
    doc=data(base/"summary.json")
    page=(base/"index.html").read_bytes()
    page_sha=sha(base/"index.html")
    if data(base/"status.json")!=stamp:
        raise ledger.SchedulingHold("Dashboard was refreshed during review")
    check()
    freeze.checked_page(doc,page)
    by_title=lambda rows:sorted(rows,key=lambda r:r["title"])
    published=[b for b in doc["blocks"] if b["status"]=="supplementary"]
    require(digest(by_title(published))==digest(by_title(cards)) and digest(doc["blocks"])==stamp["content"]
            and page_sha==stamp["html"]
            and ep.inventory(base/"supplement")==drained["packets"],"Panel readback changed")
    check()
    return dict(cohorts=12,dashboard=stamp["html"],content=stamp["content"],
                packets=drained["packets"],verified_at=stamp["verified_at"])


def parity(workspace,spec,check):
    ident=ledger.TRIAL
    tests=[]
    for distance,key in spec["smoke"]:
        check()
        sample=spec["scenarios"][str(distance)][key-inputs.FIRST]
        expected=inputs.reference(workspace,spec,ident,distance,"C")[key-inputs.FIRST]
        require(sample["key"]==key,"Unregistered rehearsal")
        replay=inputs.judge(workspace,spec,ident,distance,"C")
        check()
        started=time.monotonic()
        result=replay(sample)
        check()
        require(digest(result)==digest(expected),"Pinned simulator parity failure")
        tests.append(dict(distance=distance,key=key,row=digest(result),seconds=time.monotonic()-started))
    return dict(smoke_races=len(tests),replays=tests)


def snapshot(folder,body,check):
    """Freeze the time the verified input set closed, before rendering or retries."""
    path=folder.parent/(folder.name+"-inputs.json")
    if not path.exists():
        check()
        cutoff=datetime.now(freeze.TZ).isoformat(timespec="seconds")
        ledger._publish(path,encode(dict(body,evidence_cutoff=cutoff)))
    record=data(path)
    value=record["evidence_cutoff"]
    observed=datetime.fromisoformat(value)
    require(not path.is_symlink() and record==dict(body,evidence_cutoff=value)
            and observed.tzinfo is not None and observed.timestamp()<=time.time()
            and observed.astimezone(freeze.TZ).isoformat(timespec="seconds")==value,
            "Changed diagnostic input snapshot")
    return value


def report(lease,spec,group):
    out=ep.directory(lease.workspace)
    check=lease.validate
    rows=ledger.read_group(out,spec,group,inputs.validate,check)
    cases={}
    for ident,b in rows.items():
        check()
        cases[ident]=dict(B=b)
        for label in ("A","C"):
            cases[ident][label]={n:inputs.reference(lease.workspace,spec,ident,n,label) for n in (24,48)}
    folder=out/"reports"/str(group+1)
    registration=digest(spec)
    body=dict(registration=registration,original_packets=spec["original_packets"],
              authority=sha(out/"authorization/trial.json"),rows=digest(cases),group=group)
    cutoff=snapshot(folder,body,check)
    if not folder.exists():
        from . import endpoint_report
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            stage=Path(tmp)/"result"
            result=endpoint_report.build(stage,spec,cases,check,cutoff=cutoff)
            check()
            handover.durable(stage/"verified.json",dict(body,summary=result))
            check()
            stage.rename(folder)
            ledger.sync_parent(folder)
    manifest=data(folder/"verified.json")
    result=manifest["summary"]
    require(manifest==dict(body,summary=result) and result["evidence_cutoff"]==cutoff
            and result["checkpoints"]==len(rows)
            and result["matched_rows"]==1056*len(rows) and result["races"]==len(rows)*352
            and result["cells"]==len(rows)*6 and result["contrasts"]==len(rows)*18,
            "Mismatched cumulative report")
    files=result["files"]
    require("index.html" in files and "races.csv" in files and "verification.json" in files
            and all(sum(k.endswith(suffix) for k in files)>=6 for suffix in (".png",".svg")),
            "Missing report outputs")
    for name,h in files.items():
        check()
        require(Path(name).name==name and not (folder/name).is_symlink() and sha(folder/name)==h,
                "Report file changed")
    if group==3:
        require(result["races"]==8448 and result["eligibility"]["C-A"]==32,
                "Unexpected 24-endpoint support")
    ledger.acknowledge(out,spec,group,sha(folder/"verified.json"),check)


def work(lease):
    workspace=lease.workspace
    spec=ep.spec_for(workspace)
    root=ep.directory(workspace)
    check=lease.validate
    check()
    require(lease.authority==ledger.check_lease(ep.basis,workspace,full=True),"Changed prerequisites")
    ec.authorize(workspace,lease.stage,lease.authority)
    require(digest(spec)==lease.authority["registration"],"Wrong diagnostic lease")
    if lease.stage=="review":
        result=review_panel(workspace,check)
        require(digest(inputs.build(workspace))==digest({k:v for k,v in spec.items()
                if k not in ("analysis","resources","panel","groups","tests","smoke")}),"Lineage drift")
        result.update(parity(workspace,spec,check))
    elif lease.stage.startswith("report-"):
        index=int(lease.stage.split("-")[1])
        require(index==ledger.state(root,spec)["group"] and 0<=index<4,"Stale reporting task")
        report(lease,spec,index)
        return
    else:
        require(lease.trial or lease.stage.startswith("score-"),"Unknown phase")
        @lru_cache(maxsize=3)
        def load(ident,distance):
            return inputs.judge(workspace,spec,ident,distance)
        while ledger.run_one(root,spec,lease,load,inputs.validate):
            if lease.trial:
                break
        if not lease.trial:
            return
        packet=ledger.verify_trial(root,spec,inputs.validate,check)
        result=dict(packet=packet,review=sha(root/"authorization/review.json"))
    check()
    ec.issue(root,lease.token,dict(result=result,stage=lease.stage,token=lease.token,
             epoch=lease.epoch,worker=lease.who,basis=digest(lease.authority),scope=lease.scope))


def run(workspace,key):
    start=time.monotonic()
    while True:
        try:
            lease=ec.DiagnosticLease(workspace,key)
            break
        except (Hold,FileNotFoundError,BlockingIOError,ProcessLookupError):
            if time.monotonic()-start>=5:
                return 75
            time.sleep(.05)
        except sqlite3.OperationalError as exc:
            if ledger.contention(exc):
                return 75
            raise
    try:
        work(lease)
    except ledger.SchedulingHold:
        return 75
    except sqlite3.OperationalError as exc:
        if ledger.contention(exc):
            return 75
        raise
    except Hold as error:
        # Unclassified Holds here are from scientific checks, not admission.
        print("Diagnostic integrity check failed",error,flush=True)
        return 1
    return 0


if __name__=="__main__":
    require(len(sys.argv)==3 and sys.argv[2]=="hpo.score" and leases.TOKEN.fullmatch(sys.argv[1]),
            "A dispatcher-owned evaluation lease is required")
    os.umask(0o077)
    os.sched_setscheduler(0,os.SCHED_IDLE,os.sched_param(0))
    base=Path(__file__).resolve().parents[3]
    os.environ["MPLCONFIGDIR"]=str(ep.directory(base)/"plot-cache")
    os.environ["MPLBACKEND"]="Agg"
    sys.exit(run(base,sys.argv[1]))
