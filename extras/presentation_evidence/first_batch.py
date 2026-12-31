"""Promote one registered receipt to a full-panel lease. No simulation here."""
from contextlib import closing
from math import isfinite, isclose
import sqlite3

from . import leases, panel, roster, scoring, summary
from .safety import LOCAL, atomic, data, digest, readonly, require, sha


def _trial(base, approval):
    spec = data(base/"registration.json")
    seal = scoring.REGISTRATION
    require(sha(base/"registration.json") == digest(spec) == seal, "Changed panel")
    rank = scoring.ranks(spec)
    # Match the scoring cursor: first cohort, offset 0, smallest athlete ID, primary.
    uid = min(key for key, order in rank.items() if not order)
    entry = next(e for e in spec["roster"]["entries"] if e["id"] == uid)
    roster.verify_entry(entry)
    require(entry["event"] == "cat-running" and entry["clock"] == 256, "Trial interface")
    return dict(approval=approval, registration=seal, athlete=uid, checkpoint=entry["sha256"],
                batch=digest([seal, uid, 1, 0]), clock=entry["clock"])


def _validate_rows(rows, spec):
    """Independent adjudication consistency checks for the first 16 nominal Cat races."""
    card = spec["cards"]["cat-running"]
    require(len(rows) == panel.BATCH and
            [dict(key=r["key"], tier=r["tier"]) for r in rows] == spec["panel"][:panel.BATCH],
            "Incorrect first panel")
    summary.metrics(rows, rows)
    for r in rows:
        dt, elapsed = r["dt"], r["elapsed"]
        require(r["tier"] == "nominal" and r["sections"] == [] and
                r["distance"] == card["line"] and 0 <= r["metres"] <= card["line"]
                and 0 < dt <= elapsed <= card["cap"] and
                isclose(round(elapsed/dt)*dt, elapsed), "Trial timing or course")
        if r["finish"]:
            require(r["failure"] is None and r["metres"] == r["distance"]
                    and r["time"] == elapsed, "Trial finish")
        elif r["failure"] == "fall":
            require(0 <= r["fall_onset"] < r["fall_confirmation"] == round(elapsed/dt)
                    and r["fall_confirmation"]-r["fall_onset"] == round(.1/dt), "Trial fall")
        else:
            require(r["failure"] in ("stalled_timeout", "progressing_timeout")
                    and isclose(elapsed, card["cap"]), "Trial timeout")


def stage(workspace, root):
    """Only the authorized dispatcher calls this after qualification, before allocation.

    Repeat the receipt readback on recovery. A committed trial is never reissued.
    Reap and publish a zero-occupancy grant before allowing the first promotion.
    """
    base = root.parent/"supplement"
    approval = data(root/"approved.json")
    binding = sha(root/"approved.json")
    require(digest(approval) == binding and approval["registration"] == scoring.REGISTRATION
            and not (root/"protected-only").exists(), "Unapproved first batch")
    trial = root/"first-trial.json"
    verified = root/"first-verified.json"
    if not verified.exists():
        expected = _trial(base, binding)
        if not trial.exists():
            atomic(trial, expected)
        require(data(trial) == expected, "First authorization changed")
    spec = data(trial)
    require(spec["approval"] == binding and spec["registration"] == scoring.REGISTRATION
            and sha(trial) == digest(spec), "Stale trial authorization")
    with closing(readonly(base/"work.sqlite")) as db:
        db.row_factory = sqlite3.Row
        job = dict(db.execute("SELECT * FROM batches WHERE id=?", (spec["batch"],)).fetchone())
        require((job["seal"],job["athlete"],job["length"],job["offset"]) ==
                (scoring.REGISTRATION,spec["athlete"],1,0), "Trial metadata")
        if not verified.exists():
            require(not db.execute("SELECT 1 FROM batches WHERE id!=? AND "
                                   "(status!='deferred' OR token IS NOT NULL OR packet IS NOT NULL)",
                                   (job["id"],)).fetchone(), "Other work before trial")
        if job["status"] != "done":
            require(not verified.exists() and job["status"] in ("running","retry","deferred")
                    and job["packet"] is None, "Lost first receipt")
            return "trial"
    require(leases.TOKEN.fullmatch(job["token"]) and isfinite(job["finished"]) and
            job["finished"] > 0 and len(job["packet"]) == 64 and
            all(c in "0123456789abcdef" for c in job["packet"]), "Invalid first receipt")
    receipt = base/"receipts"/(job["packet"]+".json")
    owner_file = root/"owners"/(job["token"]+".json")
    proof = dict(**spec, packet=job["packet"], worker_record=sha(owner_file), record=digest(job))
    require(sha(receipt) == job["packet"], "Changed first receipt")
    if verified.exists():
        require(data(verified) == proof, "Stale first receipt proof")
        return "full"

    owner = data(owner_file)
    require(owner["registration"] == spec["registration"] and owner["token"] == job["token"]
            and owner["batch"] == job["id"] and owner["approval"] == binding
            and owner["stage"] == "trial" and owner["scope"] == sha(trial)
            and leases.TOKEN.fullmatch(owner["epoch"]) and leases.TOKEN.fullmatch(owner["lease"])
            and owner["worker"], "Trial lease evidence")
    grant = data(workspace/LOCAL/"grant.json")
    pool = data(root/"leases.json")
    if grant["supplementary"] or pool["leases"] or leases.live(owner["worker"]):
        return "drain"
    require(grant["epoch"] == pool["epoch"] and grant["pid"] == pool["owner"][0]
            and leases.live(pool["owner"]), "Trial release not reconciled")
    raw = data(receipt)
    require(digest(raw) == job["packet"] and raw["authorization"] == approval["permission"]
            and raw["owner"] == dict(job, status="running", packet=None, finished=None),
            "Trial packet ownership")
    registration = data(base/"registration.json")
    require(digest(registration) == scoring.REGISTRATION, "Lost registration")
    entry = next(e for e in registration["roster"]["entries"] if e["id"] == job["athlete"])
    rec = entry["record"]
    require(sha(workspace/rec.get("weights", rec["path"])) == spec["checkpoint"], "Wrong trial actor")
    _validate_rows(raw["rows"], registration)
    require(sha(root/"approved.json") == binding and not (root/"protected-only").exists(),
            "Revoked before promotion")
    atomic(verified, proof)
    return "full"
