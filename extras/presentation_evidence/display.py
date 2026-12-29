"""Offline, private, incremental evidence snapshots. No live UI or external resources."""
import base64
from collections import Counter
from contextlib import closing
from datetime import datetime
from pathlib import Path
from . import freeze
from .freeze import CUTS, TZ

from . import handover, history, official, panel, summary
from .safety import Hold, VERSION, data, encode, readonly, require, science, sha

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


def _activity(root, seal, now, counts):
    """The scheduler's heartbeat describes operations. It can never authorize a result."""
    path=root/"execution-v2/status.json"
    if not path.exists():
        monitor=path.with_name("monitor.json")
        if monitor.exists():
            record=data(monitor)
            if 0<=now.timestamp()-record["at"]<=120:
                return ("Waiting for verified mandatory completion. Retirement monitor active."
                        if record["result"]=="mandatory work pending" else
                        "Handover checks pending. Supplementary scoring withheld.")
        return "Deferred. No verified scheduler lease."
    try:
        record=data(path)
        require(record["registration"]==seal, "Wrong registration")
        require(0<=now.timestamp()-record["at"]<=120,"Stale heartbeat")
        require(record["mode"] in {"presentation","protected-only","fencing","draining","recovering"},
                "Unknown operation")
        active,residual,generic=(record[k] for k in ("active","residual","generic"))
        require(all(type(n) is int and 0<=n<=21 for n in (active,residual,generic)) and
                generic+active<=21, "Invalid worker counts")
        if record["mode"]=="presentation":
            require(not generic,"Generic jobs still active")
        state=record["mode"].replace("-"," ").capitalize()
        if now.timestamp()>=freeze.scoring_stop(root):
            state="Deadline reached"
        elif record["mode"]=="presentation":
            state="Scoring" if active else "Waiting"
        if counts.get("failed"):
            state="Verification required"
        reason=" ".join(str(record["reason"]).split())[:180]
        if "academy" in reason.lower():
            reason="Protected workloads take priority."
        eta=record.get("eta")
        estimate=(" · ETA "+datetime.fromtimestamp(eta,TZ).strftime("%d %b %H:%M Israel")
                  if eta and now.timestamp()<=eta<=freeze.scoring_stop(root) else "")
        if record.get("retired"):
            state+=" · generic HPO retired"
        return (f"{state} · {active} active · {residual} residual slots · {generic} generic"
                f"{estimate}. {reason}")
    except ERRORS:
        return "Scheduler status unavailable or stale. Allocation unknown."


def supplementary(workspace, now, *, release_record=None):
    base=workspace/"rl-presentation-local/supplement"
    seal=(base/"registration.sha256").read_text().strip()
    require(sha(base/"registration.json")==seal,"Changed roster")
    spec=data(base/"registration.json")
    panel.validate_registration(workspace,spec)
    budget=spec["budget"]
    with closing(readonly(base/"work.sqlite")) as db:
        counts=Counter()
        finished=Counter()
        for athlete,status,count in db.execute(
                "SELECT athlete,status,count(*) FROM batches WHERE seal=? GROUP BY athlete,status",(seal,)):
            counts[status]+=count
            if status=="done":
                finished[athlete]+=count
    total=budget["batches"]
    require(sum(counts.values())==total and all(n<=28 for n in finished.values()),"Invalid batch counts")
    prefix=f"{panel.LABEL} · all registered cohorts · {spec['protocol']} · {spec['revision']}"
    activity=_activity(base.parent,seal,now,counts)
    ready=[]
    if counts["done"]:
        try:
            # Early batches are private. Neither a live lease nor completed rows
            # authorize even an incremental result before package verification.
            binding=handover.release(workspace)
            checked=summary.collect(workspace,seal)
            require(handover.release(workspace)==binding,"Release changed during aggregation")
        except ERRORS:
            activity+=" G1–G10, final package or outcome checks pending. Tables withheld."
        else:
            ready=checked
            if ready and release_record is not None:
                release_record.update(binding)
    suffix=f"{spec['protocol']} · {spec['revision']}"
    checked=len(ready)
    for b in ready:
        b.update(supplement=True,version=suffix)
    if checked==len(spec["comparisons"]):
        activity="All cohorts verified. "+activity
    for g in spec["comparisons"]:
        title=f"{panel.LABEL} · {g['name']} · {suffix}"
        if any(c["title"]==title for c in ready):
            continue
        ids={i for i,j in g["pairs"]}
        n=sum(finished[i] for i in ids)
        total_group=len(ids)*28
        waiting="Awaiting verification." if n==total_group else "Incomplete."
        ready.append(dict(official.block(title,3,note=f"{g['role']} · {len(ids)} deployments. "
                    f"{n} of {total_group} batches committed. {waiting} No scientific conclusion.",
                    sources=[seal]),supplement=True,version=suffix))
    races=counts["done"]*panel.BATCH
    state=(f"{prefix}. {activity} {budget['deployments']} deployments. "
           f"{races:,} of {budget['races']:,} races committed. {total-counts['done']:,} batches remaining. "
           f"{checked} of {len(spec['comparisons'])} cohorts verified. Excluded from official selection and release.")
    return ready,state


def packet(workspace, now):
    """Build a replacement snapshot. A failed optional source cannot block other sections."""
    try:
        cards=archive()
    except ERRORS:
        cards=[dict(official.block("Historical tables",2,note="Historical checks failed."),version="Historical")]
    official_cards,status=corrected(workspace)
    cards.extend(official_cards)
    release_record={}
    try:
        extra,supplement=supplementary(workspace,now,release_record=release_record)
        cards.extend(extra)
    except ERRORS:
        supplement=f"{panel.LABEL} · all cohorts · fixed-distance-v2 · {panel.REVISION}. Held for verification."
    # Keep the provenance visible and never substitute a development result for confirmation.
    require(b"academy" not in encode([cards,supplement]).lower(),"Excluded material")
    cards.sort(key=lambda b:(not b.get("highlight",False),b["priority"],b["title"]))
    return dict(time=now.astimezone(TZ).strftime("%d %b %Y %H:%M"), blocks=cards,
                status=status+" Internal review only. Official release requires G1–G10 and final verification.",
                supplement=supplement,supplement_release=release_record or None)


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
    return freeze.refresh(workspace, packet, html, now=now)
