"""Private supplementary design and restartable batches. No production queue writes."""
from collections import Counter
from contextlib import closing
import os
from pathlib import Path
import shutil
import sqlite3
import time
import uuid

from .safety import (LOCAL, VERSION, Hold, atomic, data, digest,
                     local_output, require, science, sha)

LABEL = "Supplementary matched evaluation"
REVISION = "presentation-v1"
BATCH = 16
SECOND = 15_000_000
# Only opaque Python integer keys. No truncation or uint32 coercion before SeedSequence.
FIRST = (1 << 48) + 20261228
# Benchmarked worker seconds per 224 (mean primary, mean extended, max primary, max extended).
COST = {"cat-running": (35.9,61.1,50.0,83.4), "biped-running": (134.6,204.1,264.2,368.5),
        "cat-hurdles": (44.9,69.4,61.0,100.9), "biped-hurdles": (85.1,112.6,102.7,157.2)}
DISTANCES = {"cat-running":(110,40), "biped-running":(50,40),
             "cat-hurdles":(80,30), "biped-hurdles":(24,12)}
COUNTS = {"nominal":32, "ordinary":128, "hard":64}
ANALYSIS = {
    "role":"Descriptive only. No influence on training, eligibility, rankings, or publication.",
    "populations":"Frozen deployments separately. Compare methods only over complete paired seed blocks.",
    "endpoints":"All-start legal completion with 95% Wilson interval, mean successful m/s, "
                "joint finishers and paired speed difference, mean capped progress, failure counts.",
    "breakdown":"Each distance separately, all starts and by tier. No pooled cross-event ranks.",
    "pairing":"Same event, scenario and distance. Match actual training seed within method cohort.",
    "reference":"Per event frozen comparison anchor, plus within-cohort controls for method comparisons.",
    "selection":"No selection on this panel. Keep all registered outcomes including failures.",
    "minimum":"Display joint counts. Suppress paired pace below 20 joint finishes.",
}


def cases():
    tiers = [tier for tier,n in COUNTS.items() for _ in range(n)]
    return [{"key":FIRST+j,"tier":tier} for j,tier in enumerate(tiers)]


def disjoint(panel, registered):
    """Check reset-key namespaces, including the independent second spatial draw.

    Historic 32-bit evaluation namespaces are excluded in full, including protected
    ranges, without reading any protected bank. Also check enumerated registrations.
    """
    keys = [x["key"] for x in panel]
    require(Counter(x["tier"] for x in panel) == COUNTS, "Tier sizes")
    both = keys + [k + SECOND for k in keys]
    require(all(type(k) is int and 2**32 <= k < 2**53 for k in both), "Legacy namespace")
    require(len(set(both)) == 2*sum(COUNTS.values()), "Duplicate scenario or module")
    for k in registered:
        require(k not in both and k + SECOND not in both, "Overlapping registered key")


def benchmark(workspace):
    fixed = workspace / "rl-fixed-distance/extras/results/artifacts"
    first = fixed / "fixed-distance-v1/registration.json"
    second = fixed / "fixed-distance-v2/registration.json"
    cards = second.parent / "primary/calibration.json"
    official = workspace / LOCAL / VERSION / "protocol.json"
    spec = data(second)
    require(spec["previous_registration"] == sha(first), "Changed fixed-distance source")
    bases = [*data(first)["seed_namespaces"].values(),*spec["keys"].values()]
    keys = [k for blocks in data(official)["confirmation"].values() for block in blocks for k in block]
    require(len(keys) == 4*3*176 == len(set(keys)), "Incomplete official registration")
    # Every original fixed-distance split fits within its 100,000-key namespace.
    require(all(0 <= x < 2**32-SECOND-100000 for x in bases), "Unknown fixed panel")
    disjoint(cases(), bases + keys)
    result = {}
    for event,(line,cap) in DISTANCES.items():
        short,long = data(cards)[event],spec["extended"][event]
        require((short["line"], short["cap"], long["line"], long["cap"], long["easy"],
                 long["repeats"]) == (line,cap,line*2,cap*2,short["easy"],2), "Race rules")
        result[event] = dict(line=line,cap=cap,easy=short["easy"])
    return result, {str(f.relative_to(workspace)):sha(f) for f in (first,second,cards,official)}


def design(workspace, roster):
    from .summary import groups
    entries = roster["entries"]
    require(len({r["id"] for r in entries}) == len(entries) > 0, "Nonunique deployment")
    n = Counter(r["event"] for r in entries)
    require(set(n) == set(COST), "Missing event")
    def price(i):
        return round(sum(c*sum(COST[k][i:i+2]) for k,c in n.items()) / 3600, 3)
    cards, proof = benchmark(workspace)
    src = Path(__file__).parent
    return dict(label=LABEL, revision=REVISION, protocol="fixed-distance-v2",
                semantics=data(workspace/LOCAL/VERSION/"protocol.json")["semantics"],
                sources={f:sha(src/f) for f in ("roster.py","panel.py","safety.py","summary.py")},
                controls=proof, cards=cards, panel=cases(), second=SECOND,
                excluded="Entire legacy 32-bit domain plus registered second draws",
                analysis=ANALYSIS, roster=roster, comparisons=groups(entries),
                budget=dict(by_event=dict(n),deployments=len(entries),races=len(entries)*448,
                            batches=len(entries)*28, mean_hours=price(0),slow_hours=price(2),
                            projected_bytes=250*1024**2))


def check_scope(root):
    require(root.name == "supplement" and root.parent.name == "rl-presentation-local"
            and root.resolve() == root.absolute(), "Invalid supplementary storage")
    for child in ("work.sqlite","receipts","registration.json","registration.sha256"):
        require(not (root/child).is_symlink(), "Unsafe path")


def stage(workspace, spec):
    """Record a frozen plan. Deferred is not a claim, a retry or an authorization."""
    root = local_output(workspace) / "supplement"
    check_scope(root)
    root.mkdir(mode=0o700, exist_ok=True)
    seal = digest(spec)
    path = root/"registration.json"
    if not path.exists():
        # Exclusive complete-file publication even if two offline preparations race.
        tmp = root / (uuid.uuid4().hex + ".tmp")
        atomic(tmp,spec)
        try:
            os.link(tmp,path)
        except FileExistsError:
            pass
        finally:
            tmp.unlink()
    require(sha(path) == seal,"Existing registration differs. Preserve it.")
    binding=root/"registration.sha256"
    require(not binding.is_symlink(), "Invalid binding path")
    if not binding.exists():
        atomic(binding,(seal+"\n").encode())
    require(binding.read_text().strip()==seal,"Existing registration checksum differs.")
    with closing(sqlite3.connect(root/"work.sqlite")) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS batches(
            id TEXT PRIMARY KEY, seal TEXT, athlete TEXT, length INTEGER, offset INTEGER,
            priority INTEGER, status TEXT, token TEXT, packet TEXT, finished REAL)""")
        require(not db.execute("SELECT 1 FROM batches WHERE seal != ?",(seal,)).fetchone(),
                "Different study")
        for r in spec["roster"]["entries"]:
            for length in (1,2):
                for start in range(0,224,BATCH):
                    i = digest([seal,r["id"],length,start])
                    db.execute("INSERT OR IGNORE INTO batches VALUES (?,?,?,?,?,?,'deferred',NULL,NULL,NULL)",
                               (i,seal,r["id"],length,start,r["priority"]))
        require(db.execute("SELECT count(*) FROM batches").fetchone()[0] ==
                spec["budget"]["batches"], "Missing or extra batches")
    return seal


def capacity(workspace, status, grant, now, free_shared, free_linux, projected):
    """Resource vetoes only. A positive check is NEVER a grant."""
    require(0 <= now-grant["at"] < 20 and 0 <= now-status["at"] < 600, "Stale snapshot")
    require(grant["healthy"] and not status["blocked"] and status["health"], "Campaign unhealthy")
    require(status["slower"]["all"] <= 1798603200 or status["phase"]=="mandatory studies verified",
            "Protect mandatory completion")
    require(now < 1798646400 and not (workspace/LOCAL/"hold").exists(), "Deadline or hold")
    counts = [grant[k] for k in ("corrected","generic","visual","critic_requested")]
    require(all(0 <= c <= 21 for c in counts) and sum(counts) < 21 and
            grant["generic_budget"] > grant["generic"], "No residual slot")
    g = 1 << 30
    require(free_shared > 25*g + max(21*(g//8),grant["usage"]["projected"]) +
            3*g//2 + 2*g + projected and free_linux > 21*g + 21*(g//8) + 2*g + projected,
            "Storage headroom")


class Deferred:
    """The running dispatcher has no residual-slot hook. Always fail closed."""
    registration = None

    def validate(self):
        raise Hold("No verified dispatcher lease. Supplementary scoring deferred.")


def validate_registration(workspace, spec):
    for name, expected in spec["sources"].items():
        require(sha(Path(__file__).parent / name) == expected, "Supplement implementation changed")
    cards, proof = benchmark(workspace)
    require((cards,proof,cases(),ANALYSIS) ==
            (spec["cards"],spec["controls"],spec["panel"],spec["analysis"]), "Registration mismatch")


class Batch:
    """One bounded unit of work inside a future dispatcher-owned residual slot.

    The deployed companion supplies Deferred only. There is no standalone launcher,
    force switch, demand reservation or autonomous reaping of live workers.
    """
    def __init__(self, workspace, lease):
        self.workspace, self.lease = workspace, lease
        self.root = workspace / "rl-presentation-local/supplement"
        check_scope(self.root)
        self.spec = data(self.root/"registration.json")
        self.seal = digest(self.spec)
        self.auth = None
        require(lease.registration == self.seal, "Wrong registration")

    def resources(self):
        self.lease.validate()
        shared = Path('/mnt/shared')
        require(shared.is_mount(), "Shared storage missing")
        local = self.workspace/LOCAL
        capacity(self.workspace, data(local/"status.json"), data(local/"grant.json"), time.time(),
                 shutil.disk_usage(shared).free, shutil.disk_usage(self.workspace).free,
                 self.spec["budget"]["projected_bytes"])

    def check(self):
        self.resources()
        require(sha(self.root/"registration.json")==self.seal and
                (self.root/"registration.sha256").read_text().strip()==self.seal, "Changed seal")
        binding = science(self.workspace)
        require(self.auth in (None,binding), "Build changed during batch")
        self.auth = binding
        validate_registration(self.workspace,self.spec)
        self.resources()

    def transact(self, fn):
        self.check()
        with closing(sqlite3.connect(self.root/"work.sqlite")) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN IMMEDIATE")
            self.check()
            result = fn(db)
            self.check()
            return result

    def claim(self):
        def get(db):
            r = db.execute("SELECT * FROM batches WHERE status IN ('deferred','retry') AND seal=? "
                           "ORDER BY priority,offset,athlete,length LIMIT 1",(self.seal,)).fetchone()
            if not r:
                return None
            token = uuid.uuid4().hex
            db.execute("UPDATE batches SET token=?,status='running' WHERE id=?",(token,r["id"]))
            require(r["id"]==digest([self.seal,r["athlete"],r["length"],r["offset"]]),"Wrong batch")
            return dict(r,token=token,status="running")
        return self.transact(get)

    def recover(self, job, token):
        def reset(db):
            self.lease.verify_released(token)
            changed = db.execute("UPDATE batches SET status='retry',token=NULL WHERE id=? AND token=? "
                                 "AND seal=? AND status='running'",(job,token,self.seal))
            require(changed.rowcount == 1, "Stale recovery token")
        self.transact(reset)

    def finish(self, job, rows):
        self.check()
        expected = self.spec["panel"][job["offset"]:job["offset"]+BATCH]
        require(len(rows)==BATCH and [(r["key"], r["tier"]) for r in rows] ==
                [(r["key"],r["tier"]) for r in expected], "Wrong or partial batch")
        packet = dict(owner=job,authorization=self.auth,rows=rows)
        key = digest(packet)
        atomic(self.root/"receipts"/(key+".json"),packet)
        def commit(db):
            action = db.execute("UPDATE batches SET status='done',packet=?,finished=? "
                                "WHERE id=? AND token=? AND seal=? AND status='running'",
                                (key,time.time(),job["id"],job["token"],self.seal))
            require(action.rowcount == 1,"Conflicting worker")
        self.transact(commit)



def evaluate_batch(batch):
    """Requires an actual accounted worker with the pinned judging environment.

    No service invokes this callable on a dispatcher lacking a verified lease.
    Use a new native clock per race. Never write an official receipt or cache.
    """
    from .roster import native_adapter, verify_entry
    batch.check()
    from correction import provenance
    from fixed_race import lengths, sim
    active = data(batch.workspace/LOCAL/"r41/active.json")
    require(__debug__ and Path(sim.__file__).resolve().parents[1] == Path(active["path"])
            and provenance.semantics() == batch.spec["semantics"] == active["semantics"],
            "Wrong simulator")
    job = batch.claim()
    if not job:
        return
    batch.check()
    entry = next(e for e in batch.spec["roster"]["entries"] if e["id"] == job["athlete"])
    verify_entry(entry)
    rec = entry["record"]
    source=batch.workspace / rec.get("weights",rec["path"])
    require(sha(source)==entry["sha256"], "Actor changed")
    controller = sim.load(rec)
    card = batch.spec["cards"][entry["event"]]
    n=job["length"]
    line,cap=card["line"]*n,card["cap"]*n
    rows=[]
    for case in batch.spec["panel"][job["offset"]:job["offset"]+BATCH]:
        batch.lease.validate()
        key=case["key"]
        act=native_adapter(entry, controller)
        args=(case["tier"],card["easy"],None,None,n)
        if entry["event"].endswith("running"):
            result=sim.run(rec,act,key,lengths.running(key,*args),line,cap)
        else:
            layout=lengths.hurdles(key,rec["body"],*args)
            result=sim.jump(rec,act,key,layout,cap,line=line,native_sensors=True)
        require(result["key"]==key and result["distance"]==line,"Unmatched race")
        rows.append(dict(result, tier=case["tier"]))
    require(sha(source)==entry["sha256"], "Actor changed during evaluation")
    batch.finish(job, rows)
