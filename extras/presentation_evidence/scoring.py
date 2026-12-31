"""Presentation execution v2. Use only dispatcher-issued, revocable residual leases.

Scientific inputs, batch identities, receipts and aggregation belong to the
original sealed design. Dispatch order and private interruption recovery live here.
"""
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import uuid

from . import panel, roster, summary
from .safety import LOCAL, data, digest, encode, readonly, require, sha

REGISTRATION = "de8ffc06284fbc76e989c56be50e783e3fa3ccdb5ada211d4cdd7cb734e14b75"
REVISION = "presentation-execution-v2"
ORDER = (
    "cat-running representatives", "cat-hurdles representatives",
    "biped-hurdles representatives", "biped-running representatives",
    "original-12.8", "20 s pilot", "endurance", "tier1-cat", "tier1-biped",
    "geometry", "walker1", "walker3",
)
NEW_DEPLOYMENTS = (3, 3, 4, 10, 24, 3, 9, 6, 9, 6, 2, 2)


def ranks(spec):
    """First requesting cohort owns each shared deployment exactly once."""
    groups = {g["name"]: g for g in spec["comparisons"]}
    require(set(groups) == set(ORDER) and len(spec["comparisons"]) == len(ORDER),
            "Unknown or missing supplementary cohort")
    result = {}
    for rank, name in enumerate(ORDER):
        for entrant, reference in groups[name]["pairs"]:
            result.setdefault(entrant, rank)
            result.setdefault(reference, rank)
    require(Counter(result.values()) == dict(enumerate(NEW_DEPLOYMENTS)),
            "Deployment coverage changed")
    return result


def verify(workspace, expected=None):
    """Read-only compatibility proof for the execution manifest. Grants no lease."""
    if expected is None:
        expected = REGISTRATION
    root = workspace / "rl-presentation-local/supplement"
    panel.check_scope(root)
    path = root / "registration.json"
    spec = data(path)
    require(expected == REGISTRATION == digest(spec) == sha(path) ==
            (root / "registration.sha256").read_text().strip(), "Unexpected registration")
    panel.validate_registration(workspace, spec)
    entries = spec["roster"]["entries"]
    require(spec["comparisons"] == summary.groups(entries), "Cohort definition changed")
    priorities = ranks(spec)
    require(set(priorities) == {e["id"] for e in entries} and
            len(entries) == spec["budget"]["deployments"] == 81 and
            len({e["sha256"] for e in entries}) == 77, "Changed athlete inventory")
    ids = {}
    for e in entries:
        roster.verify_entry(e)
        for length in (1, 2):
            for offset in range(0, 224, panel.BATCH):
                key = digest([expected, e["id"], length, offset])
                ids[key] = (expected, e["id"], length, offset, e["priority"])
    with closing(readonly(root / "work.sqlite")) as db:
        actual = {k: tuple(v) for k, *v in db.execute(
            "SELECT id,seal,athlete,length,offset,priority FROM batches")}
    require(ids == actual and len(ids) == spec["budget"]["batches"] == 2268 and
            spec["budget"]["races"] == len(ids) * panel.BATCH == 36288,
            "Unregistered or missing batch")
    return dict(registration=expected, protocol=spec["protocol"], revision=REVISION,
                semantics=spec["semantics"], original_sources=spec["sources"],
                source_sha256=sha(Path(__file__)), order=list(ORDER),
                batches=len(ids), batch_ids_sha256=digest(sorted(ids)), races=36288)


class ResidualBatch(panel.Batch):
    """The scheduler accounts for this specific worker independently of generic HPO."""
    def __init__(self, workspace, lease):
        super().__init__(workspace, lease)
        require(self.seal == REGISTRATION, "Unknown registration")
        self.priority = ranks(self.spec)

    def resources(self):
        # The lease owner enforces storage, hard stops, authorization and the
        # combined ceiling. In particular, generic_budget=0 is not a slot veto.
        self.lease.validate()

    def claim(self):
        def take(db):
            db.execute("""CREATE TABLE IF NOT EXISTS progress_v2(
                batch TEXT PRIMARY KEY, content BLOB NOT NULL, sha TEXT NOT NULL)""")
            db.execute("""CREATE TRIGGER IF NOT EXISTS compact_v2 AFTER UPDATE OF status ON batches
                WHEN NEW.status='done' BEGIN DELETE FROM progress_v2 WHERE batch=NEW.id; END""")
            # Close the current cohort before even claiming the next. Include
            # in-flight owners in the barrier so slow races cannot be bypassed.
            rows = list(db.execute("SELECT * FROM batches WHERE seal=? AND status!='done'",
                                   (self.seal,)))
            if not rows:
                return None
            require(all(r["status"] in ("deferred","retry","running") for r in rows),
                    "Unresolved batch status")
            first = min(self.priority[r["athlete"]] for r in rows)
            row = min((r for r in rows if self.priority[r["athlete"]]==first and
                       r["status"]!="running"),
                      key=lambda r: (r["offset"],r["athlete"],r["length"]),default=None)
            if row is None:
                return None
            require(row["token"] is None and row["packet"] is None and
                    row["id"] == digest([self.seal, row["athlete"], row["length"], row["offset"]]),
                    "Invalid claim identity")
            token = uuid.uuid4().hex
            self.lease.bind(token, row["id"])
            changed = db.execute("UPDATE batches SET token=?,status='running' WHERE id=? "
                                 "AND status IN ('deferred','retry') AND token IS NULL", (token, row["id"]))
            require(changed.rowcount == 1, "Lost claim")
            return dict(row, token=token, status="running")
        return self.transact(take)

    def progress(self, job, row=None):
        """Append one checked result or return the previous owner's committed prefix."""
        self.lease.allow(job["id"])
        self.resources()
        with closing(sqlite3.connect(self.root / "work.sqlite")) as db, db:
            db.execute("BEGIN IMMEDIATE")
            require(db.execute("SELECT token,status,seal FROM batches WHERE id=?",
                               (job["id"],)).fetchone() == (job["token"], "running", self.seal),
                    "Released or foreign owner")
            previous = db.execute("SELECT content,sha FROM progress_v2 WHERE batch=?", (job["id"],)).fetchone()
            identity = [REVISION, self.seal, job["id"], list(self.auth), self.lease.scope]
            rows = []
            if previous:
                stored = json.loads(previous[0])
                require(digest(stored) == previous[1] and stored["identity"] == identity,
                        "Changed partial evidence or authorization")
                rows = stored["rows"]
            if row is not None:
                rows.append(row)
            cases = self.spec["panel"][job["offset"]:job["offset"]+len(rows)]
            require(len(rows) <= panel.BATCH and
                    [{"key": r["key"], "tier": r["tier"]} for r in rows] == cases,
                    "Out-of-order race")
            if row is not None:
                payload = dict(identity=identity, writer=job["token"], rows=rows)
                db.execute("INSERT OR REPLACE INTO progress_v2 VALUES (?,?,?)",
                           (job["id"], encode(payload), digest(payload)))
            self.resources()
            return rows


def recover(workspace, lease, token):
    """Only an independently confirmed exited worker's batch may return to the queue."""
    batch = ResidualBatch(workspace, lease)
    batch.check()
    with closing(readonly(batch.root / "work.sqlite")) as db:
        row = db.execute("SELECT id FROM batches WHERE status='running' AND token=? AND seal=?",
                         (token, batch.seal)).fetchone()
    if not row:
        return False
    lease.allow(row[0])
    batch.recover(row[0], token)
    return True


BRIDGE = "36d7850e13180e3271acef41813ccaa3ef8453f00ef789a5a0d3c8d8b88d677c"
EXECUTION = "1681ca57c73c5c6f9d38f66504b46aa3125bb50ad2561c6566f5d6fbf9be8d78"


def simulator_binding(workspace, registered, active):
    """The v1 panel records the protocol producer, not the current execution ID."""
    if registered == active["semantics"]:
        return None
    name = "correction/compatibility.json"
    path = Path(active["path"])/name
    require(sha(path)==BRIDGE==active["files"][name] and active["semantics"]==EXECUTION,
            "Unknown compatibility bridge")
    link = data(path)
    protocol = workspace/LOCAL/panel.VERSION/"protocol.json"
    record = data(protocol)
    require(registered==link["legacy"]==record["semantics"] and
            record["sources"]==link["producer"] and record["revision"]==link["revision"] and
            digest(record)==link["registration"] and sha(protocol)==active["protocol"] and
            digest(link["consumer"])==active["writer"] and
            all(active["files"][k]==v for k,v in link["consumer"].items()) and
            all(link["producer"][k]==link["consumer"][k] for k in
                ("fixed_race/sim.py","fixed_race/lengths.py","fixed_race/courses.py",
                 "fixed_race/interventions.py","athlete_audit/cat_falls.py")),
            "Unverified protocol or judging lineage")
    return record


def _judge(batch, entry, length):
    """Load the pinned fixed-distance engine only inside an accounted worker."""
    from correction import provenance
    from fixed_race import lengths, sim
    active = data(batch.workspace / LOCAL / "r41/active.json")
    require(__debug__ and all(Path(m.__file__).resolve().parents[1] == Path(active["path"])
                              for m in (sim, lengths, provenance)) and
            provenance.semantics() == active["semantics"],
            "Unregistered simulator")
    record = simulator_binding(batch.workspace,batch.spec["semantics"],active)
    if record is not None:
        provenance.registration(record)  # Also checks the runtime and predecessor fingerprint.
    controller = sim.load(entry["record"])
    card = batch.spec["cards"][entry["event"]]
    line, cap = card["line"]*length, card["cap"]*length

    def race(case):
        key = case["key"]
        act = roster.native_adapter(entry, controller)
        args = (case["tier"], card["easy"], None, None, length)
        rec = entry["record"]
        if entry["event"].endswith("running"):
            return sim.run(rec, act, key, lengths.running(key, *args), line, cap)
        layout = lengths.hurdles(key, rec["body"], *args)
        return sim.jump(rec, act, key, layout, cap, line=line, native_sensors=True)
    return race


def run_one(workspace, lease):
    """Run at most one batch. Dispatcher owns release and recovery of every token."""
    batch = ResidualBatch(workspace, lease)
    job = batch.claim()
    if job is None:
        return False
    batch.check()
    entry = next(e for e in batch.spec["roster"]["entries"] if e["id"] == job["athlete"])
    roster.verify_entry(entry)
    rec = entry["record"]
    source = workspace / rec.get("weights", rec["path"])
    require(sha(source) == entry["sha256"], "Wrong checkpoint")
    rows = batch.progress(job)
    cases = batch.spec["panel"][job["offset"]:job["offset"]+panel.BATCH]
    line = job["length"] * batch.spec["cards"][entry["event"]]["line"]
    if len(rows) < panel.BATCH:
        race = _judge(batch, entry, job["length"])
        for case in cases[len(rows):]:
            batch.resources()
            row = race(case)
            require(row["key"] == case["key"] and row["distance"] == line, "Unmatched race")
            rows = batch.progress(job, dict(row, tier=case["tier"]))
    require(sha(source) == entry["sha256"] and all(r["distance"] == line for r in rows),
            "Checkpoint or distance changed")
    summary.metrics(rows, rows)  # Validate finish, failure, support and finite values.
    lease.allow(job["id"])
    batch.finish(job, rows)
    return True
