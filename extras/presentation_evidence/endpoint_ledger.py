"""Isolated validation B receipts. Only a live diagnostic lease may score or recover."""
from contextlib import closing, contextmanager
import json
import os
import re
import sqlite3
import time
import uuid

from . import leases
from .safety import Hold, atomic, digest, encode, readonly, require, sha

VERSION = "final-endpoint-diagnostic-v1"
BATCH = 16
LIMIT = 3
HASH = re.compile(r"[a-f0-9]{64}")
TRIAL = "Fast-B-speed0.1-gae0.995-kl0-209101-12582912"


class SchedulingHold(Hold):
    """A scheduling check denied access. Never debit a scientific failure."""


def check_lease(check, *args, **kwargs):
    """Classify at the scheduling boundary, even if a second read would pass."""
    try:
        return check(*args, **kwargs)
    except SchedulingHold:
        raise
    except (Hold, FileNotFoundError, BlockingIOError, ProcessLookupError) as exc:
        raise SchedulingHold(str(exc)) from exc


def contention(exc):
    """Follow explicit causes and implicit wrappers, including safety.science's Hold."""
    seen=set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc,sqlite3.Error):
            # The low byte also identifies extended BUSY and LOCKED codes.
            code=getattr(exc,"sqlite_errorcode",None)
            if isinstance(code,int) and (code & 255) in (sqlite3.SQLITE_BUSY,sqlite3.SQLITE_LOCKED):
                return True
        # An explicit cause identifies the failure more precisely than an
        # unrelated exception being handled at the time.
        exc=exc.__cause__ if exc.__cause__ is not None else exc.__context__
    return False


def _scope(root):
    require(root.name == VERSION and root.parent.name == "rl-presentation-local"
            and root.resolve() == root.absolute(), "Diagnostic path redirected")
    for name in ("work.sqlite", "registration.json", "registration.sha256", "receipts", "ledger-seal.json"):
        require(not (root/name).is_symlink(), "Unsafe diagnostic path")


def sync_parent(path):
    """Flush the directory containing a newly published report or receipt."""
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _publish(path, content):
    """Link complete bytes exactly once. A retry cannot replace an earlier result."""
    if not path.exists():
        tmp = path.with_name(uuid.uuid4().hex + ".tmp")
        atomic(tmp, content)
        try:
            os.link(tmp, path)
        except FileExistsError:
            pass
        finally:
            tmp.unlink()
        sync_parent(path)
    require(not path.is_symlink() and path.read_bytes() == content, "Conflicting diagnostic evidence")


def _plan(spec):
    groups = spec["groups"]
    ids = [i for group in groups for i in group]
    require(spec["version"] == VERSION and groups and all(groups)
            and len(ids) == len(set(ids)) and set(ids) == set(spec["participants"])
            and ids[0] == TRIAL, "Invalid diagnostic roster or trial")
    cases = spec["scenarios"]
    n = len(cases["24"])
    require(n and n % BATCH == 0 and len(cases["48"]) == n, "Invalid race count")
    return [(group, ident, distance, offset)
            for group, athletes in enumerate(groups) for ident in athletes
            for distance in (24, 48) for offset in range(0, n, BATCH)]


def _seal(root, spec):
    _scope(root)
    seal = digest(spec)
    require((root/"ledger-seal.json").read_bytes()==encode(dict(registration=seal,batches=len(_plan(spec))))
            and sha(root/"registration.json") == seal and
            (root/"registration.sha256").read_bytes() == (seal+"\n").encode(),
            "Changed diagnostic registration")
    return seal


def initialize(root, spec):
    """Idempotent preparation. Never repopulate a damaged ledger or issue a lease."""
    _scope(root)
    jobs = _plan(spec)
    seal = digest(spec)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    (root/"receipts").mkdir(mode=0o700, exist_ok=True)
    path = root/"work.sqlite"
    marker = root/"ledger-seal.json"
    if not path.exists():
        require(not marker.exists() and not any((root/"receipts").iterdir()), "Missing diagnostic ledger")
        _publish(root/"registration.json", encode(spec))
        _publish(root/"registration.sha256", (seal+"\n").encode())
        tmp = root/(uuid.uuid4().hex+".sqlite")
        try:
            with closing(sqlite3.connect(tmp)) as db, db:
                db.execute("""CREATE TABLE batches(
                    id INTEGER PRIMARY KEY, cohort INTEGER, athlete TEXT, distance INTEGER,
                    offset INTEGER, seal TEXT, owner TEXT, progress BLOB, checksum TEXT,
                    packet TEXT, errors INTEGER DEFAULT 0, last_error TEXT)""")
                db.execute("CREATE TABLE reports(cohort INTEGER PRIMARY KEY, proof TEXT)")
                db.executemany("INSERT INTO batches(id,cohort,athlete,distance,offset,seal) VALUES(?,?,?,?,?,?)",
                               ((i, *job, seal) for i, job in enumerate(jobs)))
            os.link(tmp, path)
        except FileExistsError:
            pass
        finally:
            tmp.unlink(missing_ok=True)
    _publish(marker, encode(dict(registration=seal, batches=len(jobs))))
    state(root, spec)
    return seal


def _state(db, spec, seal):
    jobs = _plan(spec)
    batches = db.execute("""SELECT id,cohort,athlete,distance,offset,seal,owner,packet,errors
                             FROM batches ORDER BY id""").fetchall()
    require(len(batches) == len(jobs), "Incomplete diagnostic inventory")
    reports = list(db.execute("SELECT cohort,proof FROM reports ORDER BY cohort"))
    g = len(reports)
    require(g <= len(spec["groups"]) and all(i == j and HASH.fullmatch(h)
            for i, (j, h) in enumerate(reports)), "Invalid report frontier")
    done = active = failed = pending = 0
    for i, row in enumerate(batches):
        require(tuple(row[:6]) == (i, *jobs[i], seal), "Changed diagnostic batch")
        group = row[1]
        owner, packet, errors = row[6:]
        require(0 <= errors <= LIMIT and (group >= g or packet)
                and (group <= g or not (owner or packet or errors)), "Broken group barrier")
        if packet:
            require(HASH.fullmatch(packet) and owner and errors < LIMIT, "Invalid packet link")
            done += 1
        elif errors == LIMIT:
            failed += 1
        elif owner:
            active += 1
        elif group == g:
            pending += 1
    trial = json.loads(batches[0][6]) if batches[0][7] else None
    complete = g == len(spec["groups"])
    return dict(done=done, total=len(jobs), group=g, report=not (active or pending or failed or complete),
                complete=complete, failed=failed, active=active, pending=pending,
                trial_done=bool(trial), trial_token=trial and trial["token"],
                trial_worker=trial and trial["worker"], last_report=reports[-1][1] if reports else None)


def state(root, spec):
    seal = _seal(root, spec)
    with closing(readonly(root/"work.sqlite")) as db:
        db.execute("BEGIN")
        return _state(db, spec, seal)


@contextmanager
def _write(root, check):
    check_lease(check)
    with closing(sqlite3.connect((root/"work.sqlite").as_uri()+"?mode=rw", uri=True)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN IMMEDIATE")
        check_lease(check)
        yield db
        check_lease(check)


def _owner(lease):
    return encode(dict(token=lease.token, worker=lease.who)).decode()


def _claim(root, spec, seal, lease):
    with _write(root, lease.validate) as db:
        s = _state(db, spec, seal)
        if s["complete"] or s["report"] or s["failed"] or lease.trial == s["trial_done"]:
            return None
        stage = "trial" if lease.trial else f"score-{s['group']}"
        if getattr(lease,"stage",stage)!=stage:
            raise SchedulingHold("Foreign diagnostic phase")
        for row in db.execute("SELECT * FROM batches WHERE cohort=? AND packet IS NULL ORDER BY id",
                              (s["group"],)):
            if lease.trial and row["id"] != 0:
                return None
            if row["owner"]:
                old = json.loads(row["owner"])
                if (old["token"] == lease.token or leases.live(old["worker"])
                        or not check_lease(lease.released,old["token"],old["worker"])):
                    continue
            db.execute("UPDATE batches SET owner=? WHERE id=?", (_owner(lease),row["id"]))
            return row
    return None


def _packet(row, spec, validate):
    identity = dict(seal=row["seal"], id=row["id"], athlete=row["athlete"],
                    distance=row["distance"], offset=row["offset"])
    if row["progress"] is None:
        require(not row["checksum"], "Diagnostic progress lost")
        return dict(identity=identity, rows=[], writers=[])
    packet = json.loads(row["progress"])
    require(packet["identity"] == identity and digest(packet) == row["checksum"]
            and len(packet["writers"]) == len(packet["rows"]) <= BATCH,
            "Damaged or foreign diagnostic prefix")
    cases = spec["scenarios"][str(row["distance"])]
    for i, result in enumerate(packet["rows"]):
        validate(result, cases[row["offset"]+i])
    return packet


def _record(root, job, lease, previous, packet, *, finish=False):
    if finish:
        packet = dict(packet, committer=json.loads(_owner(lease)))
    content = encode(packet)
    key = digest(packet)
    if finish:
        check_lease(lease.validate)
        _publish(root/"receipts"/(key+".json"),content)
    with _write(root, lease.validate) as db:
        change = db.execute("""UPDATE batches SET progress=?,checksum=?,packet=?
            WHERE id=? AND owner=? AND seal=? AND packet IS NULL AND checksum IS ?""",
            (content,key,key if finish else None,job["id"],_owner(lease),job["seal"],previous))
        require(change.rowcount == 1, "Diagnostic owner or prefix changed")
    return key


def run_one(root, spec, lease, judge_factory, validate):
    """The dispatcher owns the slot. Revocations preserve the last checked race."""
    seal = _seal(root, spec)
    job = _claim(root, spec, seal, lease)
    if job is None:
        return False
    try:
        packet = _packet(job, spec, validate)
        before = job["checksum"]
        cases = spec["scenarios"][str(job["distance"])]
        if len(packet["rows"]) < BATCH:
            check_lease(lease.validate)
            race = judge_factory(job["athlete"],job["distance"])
            for j in range(len(packet["rows"]), BATCH):
                check_lease(lease.validate)
                case = cases[job["offset"]+j]
                started = time.monotonic()
                row = race(case)
                validate(row, case)
                packet["rows"].append(row)
                packet["writers"].append(dict(token=lease.token, worker=lease.who,
                                               seconds=time.monotonic()-started))
                before = _record(root,job,lease,before,packet)
        require(_seal(root,spec) == seal, "Registration drift")
        _record(root,job,lease,before,packet,finish=True)
        return True
    except SchedulingHold:
        raise
    except Exception as exc:
        if contention(exc):
            raise SchedulingHold(str(exc)) from exc
        # Only an evidence or simulator error with a still-valid grant may
        # spend a retry. Preserve ownership until the dispatcher confirms exit.
        with _write(root,lease.validate) as db:
            db.execute("""UPDATE batches SET errors=errors+1,last_error=?
                          WHERE id=? AND owner=? AND packet IS NULL""",
                       (type(exc).__name__,job["id"],_owner(lease)))
        raise


def _load(root, row, spec, validate):
    key = row["packet"]
    require(key and HASH.fullmatch(key) and row["checksum"] == key, "Missing batch receipt")
    path = root/"receipts"/(key+".json")
    packet = _packet(row,spec,validate)
    require(not path.is_symlink() and sha(path) == key and len(packet["rows"]) == BATCH
            and packet.get("committer") == json.loads(row["owner"]),
            "Unverified diagnostic receipt")
    return packet["rows"]


def verify_trial(root, spec, validate, check):
    check()
    seal = _seal(root,spec)
    with closing(readonly(root/"work.sqlite")) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        require(_state(db,spec,seal)["trial_done"], "Trial incomplete")
        row = db.execute("SELECT * FROM batches WHERE id=0").fetchone()
        _load(root,row,spec,validate)
    check()
    return row["packet"]


def read_group(root, spec, index, validate, check):
    """Read all closed cohorts through index for a cumulative report."""
    check()
    seal = _seal(root,spec)
    results = {}
    with closing(readonly(root/"work.sqlite")) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        s = _state(db,spec,seal)
        require(0 <= index < s["group"]+int(s["report"]), "Group still incomplete")
        for job in db.execute("SELECT * FROM batches WHERE cohort<=? ORDER BY id",(index,)):
            check()
            rows = results.setdefault(job["athlete"],{24:[],48:[]})[job["distance"]]
            require(len(rows) == job["offset"], "Broken race order")
            rows.extend(_load(root,job,spec,validate))
    check()
    return results


def acknowledge(root, spec, index, report_digest, check):
    require(HASH.fullmatch(report_digest), "Invalid report digest")
    seal = _seal(root,spec)
    with _write(root,check) as db:
        s = _state(db,spec,seal)
        if index < s["group"]:
            prior = db.execute("SELECT proof FROM reports WHERE cohort=?",(index,)).fetchone()
            require(prior[0] == report_digest, "Conflicting verified report")
            return
        require(s["report"] and s["group"] == index, "Incomplete or out-of-order diagnostic report")
        db.execute("INSERT INTO reports VALUES(?,?)",(index,report_digest))
