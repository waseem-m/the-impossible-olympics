"""Replacement entry only after a verified, quiescent transfer of exclusive ownership.

All upstream admissions still go through the exact correction implementation. Do
not instantiate the generic runner, invoke its queue code or take a second lease.
"""
from contextlib import closing
from pathlib import Path
import fcntl
import importlib.util
import os
import subprocess
import sys
import time

from . import arena, followups, leases, recovery, scoring
from .freeze import scoring_stop
from .safety import LOCAL, VERSION, Hold, atomic, data, digest, readonly, require, science, sha


def closed(workspace):
    """Defend against a quiet tick between conditional branches or comparison stages."""
    local = workspace/LOCAL
    held = False
    with closing(readonly(local/"work.sqlite")) as db:
        db.execute("BEGIN")
        unfinished = db.execute("SELECT count(*) FROM task WHERE status!='done'").fetchone()[0]
        sealed = db.execute("SELECT receipt FROM task WHERE id='review/package' AND status='done'").fetchone()
        if unfinished==1 and sealed and followups.parked(workspace,db):
            # A durable, unclaimed optional entry is not part of mandatory
            # occupancy. Its real task, status and receipt remain untouched.
            unfinished,held=0,True
    confirmed = bool(sealed and sealed[0])
    if confirmed:
        import hashlib
        confirmed = sha(local/"receipts"/(hashlib.sha256(b"review/package").hexdigest()+".json")) == sealed[0]
    common = local/VERSION/"common"
    final = [common/f"conditional-{suffix}.json" for suffix in ("close","deferred")]
    flags = [p for p in final if p.is_file()]
    return unfinished, confirmed, ((held and not flags) or
                                  (not held and len(flags)==1 and bool(data(flags[0]))))


def visual_open(workspace, now):
    path = workspace/"rl-population-local/enabled"
    if not path.exists():
        return not arena.held(workspace)  # A missing or foreign switch is not evidence of a hold.
    return float(path.read_text()) >= now


def source(workspace):
    return workspace/"rl-correction/extras/correction/backfill.py"


def revisions(workspace):
    here = Path(__file__).resolve().parent
    protected = [source(workspace),workspace/"rl-hpo/extras/run",workspace/"rl-hpo/extras/hpo/runner.py",
                 workspace/"rl-depth/extras/fixed_race/admitted_hpo.py",
                 workspace/"rl-depth/extras/fixed_race/worker_capacity.py",
                 workspace/"rl-population/extras/population/backfill.py",
                 source(workspace).with_name("ledger.py")]
    return dict(local={p.name:sha(p) for p in sorted(here.glob("*.py"))},
                upstream={str(p.relative_to(workspace)):sha(p) for p in protected})


def compatible(workspace):
    manifest = scoring.verify(workspace)
    binding = list(science(workspace))
    raw = data(workspace/LOCAL/"r41/active.json")
    bridge = scoring.simulator_binding(workspace,manifest["semantics"],raw)
    manifest.update(execution=raw["semantics"],bridge=scoring.BRIDGE if bridge else None)
    return dict(**manifest, drivers=revisions(workspace), permission=binding,
                launcher=sha(Path(raw["path"])/"run"), workers=leases.LIMIT)


def grant_view(original, epoch, count):
    """No new admission through generic_budget. Report revoking children until actual exit."""
    info = dict(original, generic=0, generic_budget=0, supplementary=count, epoch=epoch)
    require(sum(info[k] for k in ("visual","corrected","critic_requested","supplementary"))
            <= leases.LIMIT, "Allocation exceeds capacity")
    return info


def permitted(workspace, root, now):
    require((root/"suspended.json").is_file() and not (root/"protected-only").exists(),
            "Protected-only mode")
    require((workspace/"rl-distill-hpo-local/capacity/sd-finished").is_file()
            and not visual_open(workspace,now) and closed(workspace)==(0,True,True)
            and not (workspace/LOCAL/"hold").exists(), "Open protected work")
    require(now < scoring_stop(root.parent), "Scoring closed")
    approval = data(root/"approved.json")
    suspended = data(root/"suspended.json")
    require(digest(approval)==suspended["implementation"] and
            approval["drivers"]==revisions(workspace) and
            approval["registration"]==scoring.REGISTRATION and
            approval["launcher"]==sha(Path(data(workspace/LOCAL/"r41/active.json")["path"])/"run")
            and approval["permission"]==list(science(workspace,full=False)), "Stale execution binding")
    return approval["permission"]


def remaining(workspace):
    with closing(readonly(workspace/"rl-presentation-local/supplement/work.sqlite")) as db:
        rows = dict(db.execute("SELECT status,count(*) FROM batches GROUP BY status"))
    require(set(rows)<={"deferred","retry","running","done"} and sum(rows.values())==2268,
            "Invalid panel state")
    return 2268-rows.get("done",0)


def cohort_remaining(workspace):
    base=workspace/"rl-presentation-local/supplement"
    path=base/"registration.json"
    require(sha(path)==scoring.REGISTRATION,"Stale roster")
    order=scoring.ranks(data(path))
    with closing(readonly(base/"work.sqlite")) as db:
        rows=db.execute("SELECT athlete,count(*) FROM batches WHERE status!='done' GROUP BY athlete")
        work={}
        for who,n in rows:
            rank=order[who]
            work[rank]=work.get(rank,0)+n
    return work[min(work)] if work else 0


def target(info, available, todo, now, status, stop):
    # The allocator's residual includes the existing optional processes. Reserve
    # their physical slots until exit. Never queue behind a protected request.
    leases.bounds(info,status,now,stop,info["usage"]["shared"],info["usage"]["local"])
    if any(info[k] for k in ("critic_requested","count","visual","target","corrected")):
        return 0
    return max(0,min(available,leases.LIMIT,todo))


def launch(workspace, module, group, key):
    root = leases.directory(workspace)
    revision = data(workspace/LOCAL/"r41/active.json")
    cmd = [str(Path(revision["path"])/"run"), str(Path(__file__).with_name("worker_v2.py")),
           key, "hpo.score"]
    env = dict(os.environ, OLYMPICS_PYTHON=str(workspace/".venv/bin/python"),
               OLYMPICS_STORAGE="local", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
    with (root/"worker.log").open("ab") as stream:
        proc = subprocess.Popen(cmd, stdout=stream, stderr=stream, env=env)
    for _ in range(20):
        if module.visible(proc.pid,group):
            return proc
        if proc.poll() is not None:
            break
        time.sleep(.002)
    if proc.poll() is None:
        proc.kill()
    proc.wait()
    raise Hold("Worker not counted by the upstream coordinator")


def load(workspace):
    spec = importlib.util.spec_from_file_location("protected_admissions",source(workspace))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    require(module.LIMIT == leases.LIMIT and module.LOCAL.resolve()==(workspace/LOCAL).resolve(),
            "Incompatible capacity owner")
    return module


def dispatcher(workspace, module):
    """Private import. Override only grant publication, never the protected allocator."""
    root = leases.directory(workspace)
    info = {}
    original = module.atomic
    def capture(path, row):
        require(path in (module.LOCAL/"grant.json", module.pop.LOCAL/"grant.json"),
                "Unexpected allocation write")
        info[path] = row
    module.atomic = capture

    class Controller(module.Campaign):
        def __init__(self):
            self.local, self.root = workspace/"rl-hpo-local", workspace/recovery.BASE
            self.workers, self.progress_cache = leases.LIMIT, {}
            self.lock = (self.local/"runner.lock").open("a")
            fcntl.flock(self.lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
            self.gate = module.Gate(os.environ["OLYMPICS_CAPACITY_DIR"])
            self.group = Path(self.gate.generic_cgroup.read_text().strip())
            require(str(os.getpid()) in (self.group/"cgroup.procs").read_text().split()
                    and self.gate.workers()==0, "Unreconciled group")
            self.pause = root/"pause"
            self.children, self.visual = {}, {}
            self.cooldown, self.healthy = 0, False
            self.board = module.Board()
            self.pool = leases.Pool(workspace,scoring.REGISTRATION,None)
            self.active = self.pool.children
            (root/"beats").mkdir(exist_ok=True)
            self.previous = None

        def yield_training(self, count):
            # The original allocator still handles protected yield markers.
            self.pool.renew(0,None,time.time(),None)

        def tick(self):
            now = time.time()
            self.pool.reap(now)
            self.resources()
            todo, auth, reason = 0, None, ""
            try:
                auth = permitted(workspace,root,now)
                self.pool.approval = sha(root/"approved.json")
                todo = remaining(workspace)
                next_cohort = cohort_remaining(workspace)
                if not todo:
                    reason = "Panel complete"
            except Exception as exc:
                auth,reason = None,str(exc)
            with self.gate.lock():
                info.clear()
                available = leases.LIMIT-self.allocate(self.gate.demand())
                base = info[module.LOCAL/"grant.json"]
                count = 0
                if auth and todo:
                    try:
                        require(self.gate.workers()==len(self.active)+len(self.children)+len(self.visual),
                                "Unreconciled worker count")
                        count = target(grant_view(base,self.pool.epoch,len(self.active)),
                                       available,next_cohort,time.time(),data(module.LOCAL/"status.json"),
                                       scoring_stop(root.parent))
                    except Exception as exc:
                        reason = str(exc)
                try:
                    # Bound process creation per critical section. No optional work
                    # admits a protected task or changes the upstream demand file.
                    self.pool.renew(min(count,len(self.active)+2),auth,time.time(),
                                    lambda k:launch(workspace,module,self.group,k),
                                    protected=leases.LIMIT-available)
                except Exception as exc:
                    reason = str(exc)
                    self.pool.renew(0,None,time.time(),None)
                    atomic(root/"protected-only",dict(reason=reason,at=now))
                fresh = grant_view(base,self.pool.epoch,len(self.active))
                for path in info:
                    original(path,fresh)
            running = sum(1 for _,_,a in self.active.values() if a)
            # Measured ETA only after a stable population has actually completed work.
            if not self.previous or self.previous[2]!=running or not running:
                self.previous = (now,todo,running)
            since, earlier, _ = self.previous
            eta = now+todo*(now-since)/(earlier-todo) if running and earlier>todo and now-since>60 else None
            atomic(root/"status.json",dict(at=time.time(),registration=scoring.REGISTRATION,
                   mode="presentation" if auth and not (root/"protected-only").exists() else "protected-only",
                   reason=reason,active=len(self.active),residual=count,generic=0,eta=eta,
                   owner=self.pool.owner,epoch=self.pool.epoch))

    return Controller()


def serve(workspace):
    root = leases.directory(workspace)
    require((root/"suspended.json").exists(), "Missing suspension")
    controller = dispatcher(workspace,load(workspace))
    while time.time() < recovery.WINDOW_END:
        controller.tick()
        time.sleep(3)
    controller.yield_training(0)
    # Preserve physical ownership until every admitted process has exited.
    while controller.active or controller.children or controller.visual:
        controller.tick()
        time.sleep(3)
