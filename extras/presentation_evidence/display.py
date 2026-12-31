"""Offline, private, incremental evidence snapshots. No live UI or external resources."""
import base64
from collections import Counter
from contextlib import closing
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

from . import history, official, panel, summary
from .safety import (Hold, VERSION, atomic, data, digest, encode, local_output, readonly,
                     require, science, sha)

TZ = ZoneInfo("Asia/Jerusalem")
CUTS = [datetime(2026,12,d,h,m,tzinfo=TZ) for d,h,m in
        [(29,18,0),(30,6,0),(30,18,0),(31,8,30)]]
ERRORS = official.ERRORS + (Hold, StopIteration, AttributeError)
SCHEDULE = (
    (2, "Running and hurdle transfer"),
    (3, "Corrected primary and extended races"),
    (4, "Wide and previous-policy self-distillation"),
    (5, "Living and Geometry self-distillation"),
    (6, "Weight interpolation and Final Robustness"),
    (7, "Adversarial training"),
    (8, "Critic Capacity I, II and III"),
)


def illustration(snapshot):
    task = snapshot.result("audit/historical")
    evidence = official.read(snapshot.root/"reports/historical-audit.json",task["sha"])
    rows=[]
    for p in evidence["probes"]:
        samples=p["samples"]
        require(len(samples)==176 and samples[0]["t"]==p["passed"], "Incomplete probe")
        for i in (0,50,100,150):
            sample=samples[i]
            rows.append([p["passed"],round(sample["t"],3),sample["clock"],
                         round(sample["elapsed"],3),round(sample["fade"],3)])
    require([p["passed"] for p in evidence["probes"]]==[11.8,12,12.5],"Wrong intervention")
    fixture=evidence["development_fixture"]
    tick,command = fixture["terminal_tick"],fixture["terminal_action"]
    require(tick==2565 and command==(tick+3)//4,"Changed fall example")
    return dict(official.block("The clock stops at 12 seconds. Recovery continues.", 1, "demo",
        f"Each simulated passage starts a new recovery window. A separate development example "
        f"({fixture['name']}, start {fixture['key']}) fell on physics tick {tick}, the first of "
        f"four ticks in command {command}. Checking only at the end of the command could miss "
        "that fall. Corrected training assigns terminal reward immediately.",
        ["Passage s","Simulator s","Public step","Since bar s","Recovery weight"],rows,
        ["reports/historical-audit.json",task["sha"]]),backup=True)


def corrected(workspace):
    """Provisional local review of complete comparisons. Never advance an official gate."""
    cards=[]
    try:
        snapshot=official.Snapshot(workspace)
        cards.append(illustration(snapshot))
    except ERRORS:
        cards.append(official.block("Timing demonstration",1))
    try:
        binding=science(workspace)
        verified=official.collect(workspace)
        require(science(workspace)==binding,"Verification changed during refresh")
    except ERRORS:
        # No independent results are read in the absence of a current authorization.
        try:
            progress=official.curves(official.Snapshot(workspace))
        except ERRORS:
            progress=[official.block("Learning curves",6)]
        cards.extend(progress)
        cards.extend(official.block(label,n,note="Waiting for independent verification and complete comparisons.")
                     for n,label in SCHEDULE)
        status="Corrected independent results withheld pending current G1–G7 verification."
    else:
        cards.extend(verified)
        status=f"{sum(b['status']=='verified' for b in verified)} complete corrected comparisons checked."
    for card in cards:
        card["version"]=VERSION+" · local review"
        if card["status"]=="verified":
            # A technique is not automatically a winning result. No scoring or ranking here.
            card["story"]=bool(card.get("highlight") or card.get("technique"))
            card["backup"]=not card["story"]
    return cards,status


def archive():
    records=history.historical()
    for item in records:
        item["version"]=("Historical sensor assay" if "sensor" in item["title"]
                         else "Tier 1 · 23 Dec 2026")
        item["story"]=not item["backup"]
    return records


def supplementary(workspace):
    base=workspace/"rl-presentation-local/supplement"
    seal=(base/"registration.sha256").read_text().strip()
    require(sha(base/"registration.json")==seal,"Changed roster")
    spec=data(base/"registration.json")
    panel.validate_registration(workspace,spec)
    budget=spec["budget"]
    with closing(readonly(base/"work.sqlite")) as db:
        counts=dict(db.execute("SELECT status, count(*) FROM batches WHERE seal=? GROUP BY status", (seal,)))
    require(sum(counts.values())==budget["batches"],"Missing batch records")
    ready=summary.collect(workspace,seal) if counts.get("done") else []
    suffix=f"{spec['protocol']} · {spec['revision']}"
    for b in ready:
        b.update(supplement=True,version=suffix)
    for g in spec["comparisons"]:
        title=f"{panel.LABEL} · {g['name']} · {suffix}"
        if any(c["title"]==title for c in ready):
            continue
        ready.append(dict(official.block(title,3,note=f"{g['role']}. {len(g['pairs'])} deployments. "
                "Scoring deferred. No partial result or scientific conclusion.",sources=[seal]),
                supplement=True,version=suffix))
    state=(f"{panel.LABEL} · all registered cohorts · {suffix}. "
           f"{budget['deployments']} deployments, {budget['races']:,} races planned. "
           f"{counts.get('done',0):,} of {budget['batches']:,} batches complete. "
           "No approved residual slot from the active dispatcher. Excluded from official selection and release.")
    return ready,state


def packet(workspace, now):
    """Build a replacement snapshot. A failed optional source cannot block other sections."""
    try:
        cards=archive()
    except ERRORS:
        cards=[dict(official.block("Historical tables",2,note="Historical checks failed."),version="Historical")]
    official_cards,status=corrected(workspace)
    cards.extend(official_cards)
    try:
        extra,supplement=supplementary(workspace)
        cards.extend(extra)
    except ERRORS:
        supplement=f"{panel.LABEL} · all cohorts · fixed-distance-v2 · {panel.REVISION}. Held for verification."
    # Keep the provenance visible and never substitute a development result for confirmation.
    require(b"academy" not in encode(cards).lower(),"Excluded material")
    cards.sort(key=lambda b:(not b.get("highlight",False),b["priority"],b["title"]))
    return dict(time=now.astimezone(TZ).strftime("%d %b %Y %H:%M"), blocks=cards,
                status=status+" Internal review only. Official release requires G1–G10 and final verification.",
                supplement=supplement)


def html(doc):
    images={}
    for name,expected in history.IMAGES.items():
        path=history.HERE.parent/"docs/rl-study/figures"/(name+".png")
        raw=path.read_bytes()
        require(official.sha(raw)==expected, "Unexpected historical image")
        images[name]="data:image/png;base64,"+base64.b64encode(raw).decode()
    payload=encode(dict(doc,images=images)).decode().replace("<",r"\u003c")
    return Path(__file__).with_name("dashboard.html").read_text().replace("__PACKET__",payload).encode()


def refresh(workspace, now=None):
    root=local_output(workspace)
    now=now or datetime.now(TZ)
    if (root/"sealed").exists():
        return data(root/"status.json")
    # Preserve the last *available before* each milestone. Never backdate late evidence.
    for cut in CUTS:
        frozen=root/"snapshots"/cut.strftime("%Y%m%d-%H%M.html")
        if now>=cut and not frozen.exists() and (root/"index.html").exists():
            last=data(root/"status.json")
            if last["at"]<=cut.timestamp() and last["html"]==sha(root/"index.html"):
                atomic(frozen,(root/"index.html").read_bytes())
    if now>=CUTS[-1] and (root/"status.json").exists():
        last=data(root/"status.json")
        atomic(root/"sealed",last)
        return last
    doc=packet(workspace,now)
    page=html(doc)
    report=dict(at=now.timestamp(),time=doc["time"],html=official.sha(page),
                blocks=dict(Counter(b["status"] for b in doc["blocks"])),content=digest(doc["blocks"]),
                status=doc["status"],supplement=doc["supplement"])
    atomic(root/"summary.json",doc)
    atomic(root/"index.html",page)
    atomic(root/"status.json",report)
    return report
