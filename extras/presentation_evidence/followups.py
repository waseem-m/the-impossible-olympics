"""Defer only the unopened Final follow-up dispatcher at the scheduler boundary.

A held task has no attempt, no receipt and no completion. The original registrar
creates its identity, parameters and dependencies. Routing, I depth and mandatory
confirmation have no dependency on this task. Nothing grants a permission here.
"""
from contextlib import closing
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import time

from .safety import LOCAL, VERSION, atomic, data, digest, readonly, require, science, sha

BUILD = "88d3cd54d2f5c94ad46f8437304bc291ff7bace641b4bc174b2732ccc6835949"
BASE = "40549f7532113a1f543118de4c6c7ec249a8f645d107cf8182fb06a8d55fddcc"
KEY = "conditional"
STATUS = "wait-presentation"
DEPS = {"complete/III","review/package","verified/legacy-finals","verified/earlier",
        "spacing/complete","events/v1/independent","events/v2/independent"}
# An exact single entry point. Never match branch-* as a group.
INSERT = """CREATE TRIGGER presentation_final_entry_v1 AFTER INSERT ON task
WHEN NEW.id='conditional' AND NEW.kind='branch-start' AND NEW.status='ready'
BEGIN UPDATE task SET status='wait-presentation'
 WHERE id='conditional' AND kind='branch-start' AND status='ready'; END"""
KEEP = """CREATE TRIGGER presentation_final_guard_v1 BEFORE UPDATE OF status ON task
WHEN OLD.id='conditional' AND OLD.kind='branch-start' AND
 (NEW.status='active' OR (OLD.status='wait-presentation' AND NEW.status!='wait-presentation'))
BEGIN SELECT RAISE(IGNORE); END"""
RULES = {sql.split()[2]:sql for sql in (INSERT,KEEP)}
CHILDREN = ("branch-fit","branch-advance","branch-confirm","branch-end")


def schema(db):
    all_rules = [(n,s) for n,s in db.execute(
        "SELECT name,sql FROM sqlite_master WHERE type IN ('view','trigger') ORDER BY name")]
    return (digest([(n,s) for n,s in all_rules if n not in RULES]),
            {n:s for n,s in all_rules if n in RULES})


def authority(db):
    return tuple(db.execute("SELECT build,science,matrix,delivery FROM r41_arm CROSS JOIN r41_permit "
                            "WHERE r41_arm.k=1 AND r41_permit.k=1").fetchone())


def status(db):
    row = db.execute("SELECT id,kind,rank,training,params,status,token,receipt,failures,t,finish,pid,birth "
                     "FROM task WHERE id='conditional' OR kind='branch-start'").fetchall()
    require(not db.execute("SELECT 1 FROM task WHERE kind IN (?,?,?,?) LIMIT 1",CHILDREN).fetchone(),
            "Optional descendants already exist")
    require(not db.execute("SELECT 1 FROM attempt WHERE id='conditional' LIMIT 1").fetchone(),
            "Already attempted")
    require(not db.execute("SELECT 1 FROM needs WHERE dep='conditional' LIMIT 1").fetchone(),
            "Unexpected downward dependency")
    if not row:
        return "awaiting registration"
    require(len(row)==1 and tuple(row[0][:5])==(KEY,"branch-start",55,0,"{}") and
            tuple(row[0][6:])==(None,None,0,None,None,None,None),"Changed or attempted optional job")
    require({r[0] for r in db.execute("SELECT dep FROM needs WHERE id='conditional'")}==DEPS,
            "Unexpected prerequisites")
    return row[0][5]


def apply(db, *, remove=False, expected=None):
    """One non-waiting WAL transaction. Never replace upstream triggers or re-arm."""
    db.execute("BEGIN IMMEDIATE")
    try:
        before, existing = schema(db)
        if expected is not None:
            require(before==BASE and authority(db)==expected, "Admission controls changed")
        prior=status(db)
        require(prior in ("ready",STATUS,"awaiting registration"),"Unsafe optional state")
        if remove:
            require(existing==RULES,"Missing or changed scheduling rules")
            for name in RULES:
                db.execute("DROP TRIGGER "+name)
            if prior==STATUS:
                # Existing r41 protections apply to every return to ready.
                db.execute("UPDATE task SET status='ready' WHERE id='conditional' "
                           "AND kind='branch-start' AND status='wait-presentation'")
        elif not existing:
            require(prior!=STATUS,"Unowned hold")
            for sql in RULES.values():
                db.execute(sql)
            if prior=="ready":
                db.execute("UPDATE task SET status='wait-presentation' "
                           "WHERE id='conditional' AND kind='branch-start' AND status='ready'")
        else:
            require(existing==RULES,"Changed scheduling rules")
        require(schema(db)==(before,{} if remove else RULES),"Rule verification failed")
        if expected is not None:
            require(authority(db)==expected,"Authority changed")
        db.execute("COMMIT")
    except BaseException:
        db.rollback()
        raise


def receipt(local, db, key):
    row=db.execute("SELECT token,receipt FROM task WHERE id=? AND status='done'",(key,)).fetchone()
    require(row and row[0] and row[1],"Missing "+key)
    file=local/"receipts"/(hashlib.sha256(key.encode()).hexdigest()+".json")
    require(sha(file)==row[1],"Invalid receipt for "+key)
    saved=data(file)
    require(saved["task"]==key and saved["token"]==row[0],"Stale receipt for "+key)
    return saved["result"],row[1]


def output(workspace):
    base=workspace/"rl-presentation-local"
    path=base/"execution-v2"/"final-followups"
    require(not any(p.is_symlink() for p in (base,path.parent,path)),"Unsafe archive location")
    return path


def agenda(workspace,db):
    local=workspace/LOCAL
    result,proof=receipt(local,db,"final-routing")
    route,ready=receipt(local,db,"spacing/complete")
    common=local/VERSION/"common"
    plans=common/"additional.json"
    selection=common/"route.json"
    arms=data(plans)
    require(isinstance(arms,list) and result==dict(arms=arms,source="development only")
            and data(selection)==route and route["arms"],"Unverified Final agenda")
    return dict(revision="Final follow-ups / deferred v1",study=sha(local/VERSION/"protocol.json"),
                build=BUILD,route=route,arms=arms,plan_receipt=proof,route_receipt=ready,
                route_sha256=sha(selection),agenda_sha256=sha(plans),
                dependencies=sorted(DEPS),entry=KEY,disposition="Post-presentation. No attempt.")


def parked(workspace,db):
    """Only a fully evidenced parked entry may be excluded from the operational wait."""
    if schema(db)!=(BASE,RULES) or authority(db)[0]!=BUILD or status(db)!=STATUS:
        return False
    if db.execute("SELECT 1 FROM task WHERE status!='done' AND id!='conditional' LIMIT 1").fetchone():
        return False
    for dep in DEPS:
        receipt(workspace/LOCAL,db,dep)
    frozen=output(workspace)/"agenda.json"
    return (frozen.is_file() and not frozen.is_symlink() and sha(frozen)==digest(agenda(workspace,db)))


def observe(workspace):
    """Archive the original routing output without touching the campaign or replaying it."""
    root=output(workspace)
    with closing(readonly(workspace/LOCAL/"work.sqlite")) as db:
        db.execute("BEGIN")
        base, rules=schema(db)
        require(base==BASE and rules==RULES and authority(db)[0]==BUILD,"Unverified scheduling hold")
        state=status(db)
        require(state in (STATUS,"awaiting registration"),"Admission not held")
        proof=None
        if db.execute("SELECT 1 FROM task WHERE id='final-routing' AND status='done'").fetchone():
            doc=agenda(workspace,db)
            target=root/"agenda.json"
            if not target.exists():
                atomic(target,doc)
            require(sha(target)==digest(doc),"Conflicting archive")
            proof=dict(checksum=sha(target),blocks=len(doc["arms"]))
    report=dict(at=time.time(),state=state,scope="Final exploratory follow-ups only",
                agenda=proof,rules=digest(RULES),build=BUILD,attempts=0)
    atomic(root/"status.json",report)
    return report


def change(workspace, *, remove=False):
    """Operation on this particular verified installation only. No scheduler imports."""
    local=workspace/LOCAL
    require(local.is_dir() and not local.is_symlink() and not (local/"work.sqlite").is_symlink(),
            "Invalid board")
    check=science(workspace)
    require(check[0]==BUILD,"Unexpected running revision")
    gates=data(local/"r41/status41.json")
    require(gates["passed"]==["G"+str(i) for i in range(1,11)] and gates["delivery"] and gates["matrix"],
            "Missing current G1–G10")
    expected=(*check,gates["matrix"],gates["delivery"])
    if remove:
        # No live rollback while the presentation runner relies on this deferral.
        require(not (output(workspace).parent/"suspended.json").exists(),
                "Reconcile the exclusive owner first")
    with closing(sqlite3.connect((local/"work.sqlite").as_uri()+"?mode=rw",
                uri=True,isolation_level=None,timeout=0)) as db:
        require(db.execute("PRAGMA journal_mode").fetchone()[0]=="wal","Not the deployed WAL")
        db.execute("PRAGMA wal_autocheckpoint=0")
        with closing(sqlite3.connect(":memory:",isolation_level=None)) as clone:
            db.backup(clone,sleep=.01)
            apply(clone,remove=remove,expected=expected)
        grant=data(local/"grant.json")
        require(0<=time.time()-grant["at"]<20 and grant["healthy"] and
                "nanosleep" in Path(f"/proc/{grant['pid']}/wchan").read_text(),
                "Wait for the normal dispatch sleep")
        start=time.monotonic()
        apply(db,remove=remove,expected=expected)
        elapsed=time.monotonic()-start
    record=dict(at=time.time(),action="release" if remove else "defer",
                gates=expected,ops=digest(RULES),elapsed_seconds=elapsed)
    atomic(output(workspace)/("operation-"+str(time.time_ns())+".json"),record)
    require(science(workspace)==check,"Review current permission binding")
    return record if remove else observe(workspace)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["status","defer","release"],default="status",nargs="?")
    args=parser.parse_args()
    workspace=Path(__file__).resolve().parents[3]
    if args.mode=="status":
        with closing(readonly(workspace/LOCAL/"work.sqlite")) as db:
            base,rules=schema(db)
            out=dict(registered=status(db),base_matches=base==BASE,rules_match=rules==RULES)
    else:
        out=change(workspace,remove=args.mode=="release")
    print(json.dumps(out,sort_keys=True))


if __name__=="__main__":
    main()
