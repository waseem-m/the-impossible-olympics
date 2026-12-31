"""Bounded refreshes before each cut. No stale page can become a new snapshot."""
from collections import Counter
from datetime import datetime
import json
import math
from zoneinfo import ZoneInfo

from . import handover
from .safety import Hold, atomic, data, digest, local_output, require, science, sha

TZ = ZoneInfo("Asia/Jerusalem")
CUTS = [datetime(2026, 12, d, h, m, tzinfo=TZ) for d,h,m in
        [(29,18,0), (30,6,0), (30,18,0), (31,8,30)]]
PRESENTATION = CUTS[2]
MAX_TRIES = 3


def reserve(root):
    """Keep three observed full refreshes, plus retry overhead, available before each cut."""
    record=root/"refresh-cost.json"
    peak=data(record)["peak_seconds"] if record.exists() else 0
    require(0 <= peak < 86400, "Invalid refresh cost")
    return max(900, MAX_TRIES*(math.ceil(peak)+30))


def scoring_stop(root):
    return PRESENTATION.timestamp()-2*reserve(root)


def checked_page(doc,page):
    """Read back the self-contained browser payload, including table dimensions and sources."""
    marker=b'<script type="application/json" id="packet">'
    require(page.startswith(b"<!doctype html>") and page.count(marker)==1 and
            b'__PACKET__' not in page and b"render();" in page and
            page.rstrip().endswith(b"</html>"), "Incomplete page")
    raw=page.split(marker,1)[1].split(b"</script>",1)[0]
    embedded=json.loads(raw)
    images=embedded.pop("images")
    require(digest(embedded)==digest(doc) and b"academy" not in raw.lower(), "Browser/table mismatch")
    require(len([r for r in doc["blocks"] if r["status"]=="historical"])==5,"Historical evidence missing")
    for b in doc["blocks"]:
        rows,columns=b["rows"],b["columns"]
        if b["status"]=="pending":
            require(not rows and not b.get("story"),"Partial result")
            continue
        require(rows and columns and b["sources"] and b["version"] and
                all(len(r)==len(columns) for r in rows), "Incomplete evidence")
        if b.get("image"):
            require(images[b["image"]].startswith("data:image/png;base64,"),"Missing figure")
        if b.get("supplement"):
            require(b["status"]=="supplementary" and
                    b["title"].startswith("Supplementary matched evaluation · ") and
                    b["title"].endswith(b["version"]), "Missing supplementary label")


def _paths(root, cut):
    base=root/"snapshots"/cut.strftime("%Y%m%d-%H%M")
    return base.with_suffix(".html"),base.with_suffix(".json"),base.with_suffix(".attempts.json")


def _receipt(page, proof, cut):
    record=data(proof)
    require(record["cut"]==cut.timestamp() and
            record["cut"]-record["reserve_seconds"]<=record["at"]<=record["verified_at"]<record["cut"]
            and sha(page)==record["html"],"Unverified or late freeze")
    return record


def outcomes(root, now=None):
    """A missed refresh is always explicit, even if the timer itself was offline."""
    current=now or datetime.now(TZ)
    report={}
    for cut in CUTS:
        page,proof,journal=_paths(root,cut)
        row={"status":"pending" if current<cut else "missed. Previous evidence may be stale"}
        if journal.exists():
            row["attempts"]=len(data(journal))
        if proof.exists():
            try:
                commit=_receipt(page,proof,cut)
            except (OSError,ValueError,KeyError,TypeError,Hold):
                row["status"]="damaged. Do not use"
            else:
                row.update(status="verified",observed=commit["time"],html=commit["html"])
        report[cut.isoformat()]=row
    return report


def _start(root, at, seconds):
    """Record each attempt before any IO that might fail or be killed by a timeout."""
    errors=[]
    for cut in CUTS:
        page,proof,journal=_paths(root,cut)
        if proof.exists():
            try:
                _receipt(page,proof,cut)
            except (OSError,ValueError,KeyError,TypeError,Hold):
                errors.append(cut)
            continue
        if cut.timestamp()<=at:
            errors.append(cut)
        elif cut.timestamp()-at<=seconds:
            runs=data(journal) if journal.exists() else []
            if len(runs)<MAX_TRIES:
                runs.append(at)
                atomic(journal,runs)
                return cut,errors
    return None,errors


def _warning(root, missed):
    if not missed:
        return ""
    text=", ".join(d.strftime("%d %b %H:%M") for d in missed)
    warning=f"Freeze unavailable ({text} Israel). Prior snapshots may be stale. Check the evidence times."
    atomic(root/"snapshots/WARNING.txt",(warning+"\n").encode())
    return warning


def refresh(workspace, packet, render, now=None):
    """Only the private timer calls this function. The command holds refresh.lock."""
    root=local_output(workspace)
    if (root/"sealed").exists():
        return data(root/"sealed")
    current=lambda: now or datetime.now(TZ)
    start=current()
    at=start.timestamp()
    seconds=reserve(root)
    cut,missed=_start(root,at,seconds)
    warning=_warning(root,missed)
    if start>=CUTS[-1]:
        # A late run may record a missed milestone, never regenerate its evidence.
        status=dict(at=at,closed=True,warning=warning)
        atomic(root/"sealed",status)
        return status
    report_path=root
    if start>=PRESENTATION or _paths(root,PRESENTATION)[1].exists():
        report_path=root/"research"
        require(not report_path.is_symlink(),"Unsafe research path")
    try:
        before=science(workspace,full=False)
    except Hold:
        before=None
    doc=packet(workspace,start)
    independent=any(c["status"] in ("verified","supplementary") for c in doc["blocks"])
    if independent:
        require(before, "Authorization changed during refresh")
    purpose=("Research update outside classroom evidence" if report_path!=root
             else "Classroom preparation")
    doc["notice"]=warning
    doc["scope"]=purpose
    doc["expires"]=PRESENTATION.timestamp() if report_path==root and cut!=PRESENTATION else None
    content=render(doc)
    checked_page(doc,content)
    has_panel=any(c["status"]=="supplementary" for c in doc["blocks"])
    def check_panel():
        if has_panel:
            require(handover.release(workspace)==doc["supplement_release"],
                    "Supplementary publication revoked")
    check_panel()
    slot=root/"review/refresh.html"
    atomic(slot,content)
    require(slot.read_bytes()==content,"Browser payload readback")
    verified=sha(slot)
    if independent:
        require(science(workspace,full=False)==before,"Authorization revoked during refresh")
    check_panel()
    done=current().timestamp()
    require(done>=at,"Clock moved backwards")
    prior=root/"refresh-cost.json"
    peak=data(prior)["peak_seconds"] if prior.exists() else 0
    atomic(prior,dict(peak_seconds=max(peak,done-at),last_seconds=done-at))
    report=dict(at=at,time=doc["time"],verified_at=done,html=verified,
                blocks=dict(Counter(b["status"] for b in doc["blocks"])),content=digest(doc["blocks"]),
                status=doc["status"],supplement=doc["supplement"],warning=warning,
                supplement_release=doc.get("supplement_release"),
                scoring_stop=scoring_stop(root),scope=purpose)
    if cut is not None:
        page,proof,journal=_paths(root,cut)
        require(not proof.exists(), "Immutable snapshot")
        require(done<cut.timestamp(), "Refresh exceeded cutoff")
        # A partial prior write has no commit marker and is not a released snapshot.
        atomic(page,content)
        require(sha(page)==verified,"Snapshot differs from verified page")
        check_panel()
        finished=current().timestamp()
        require(done<=finished<cut.timestamp(),"Snapshot exceeded cutoff")
        commit=dict(report,cut=cut.timestamp(),reserve_seconds=seconds,verified_at=finished,
                    attempt=len(data(journal)),certificate=before if independent else None)
        atomic(proof,commit)
        _receipt(page,proof,cut)
        report["frozen"]=str(page.name)
    if report_path==root:
        require(done<PRESENTATION.timestamp(),"Classroom deadline passed")
    atomic(report_path/"summary.json",doc)
    atomic(report_path/"index.html",content)
    atomic(report_path/"status.json",report)
    return report
