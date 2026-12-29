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
import uuid

from . import arena, followups, leases, recovery, scoring, first_batch, handover, residual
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
                 source(workspace).with_name("ledger.py"),workspace/"rl-hpo/extras/tier1/common.py",
                 workspace/"rl-hpo/extras/hpo/fit.py",workspace/"rl-hpo/extras/hpo/design.py",
                 workspace/"rl-hpo/extras/hpo/score.py",workspace/"rl-hpo/extras/hpo/queue.py"]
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
    from .qualification import clearance
    require((root/"retired.json").is_file() and (root/"transferred").is_file()
            and not (root/"terminal.json").exists() and not (root/"protected-only").exists(),
            "Protected-only mode")
    require((workspace/"rl-distill-hpo-local/capacity/sd-finished").is_file()
            and not visual_open(workspace,now)
            and (residual.concurrent(root) or closed(workspace)==(0,True,True))
            and not (workspace/LOCAL/"hold").exists(), "Open protected work")
    require(now < scoring_stop(root.parent), "Scoring closed")
    approval = data(root/"approved.json")
    require(approval==clearance(workspace,root) and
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


def target(info, available, todo, now, status, stop, *, reserve=None):
    # The allocator's residual includes the existing optional processes. Reserve
    # their physical slots until exit. Never queue behind a protected request.
    leases.bounds(info,status,now,stop,info["usage"]["shared"],info["usage"]["local"])
    if reserve is not None:
        require(type(reserve) is int and reserve>=0, "Invalid protected reserve")
        return max(0,min(todo, min(available,residual.room(info))-reserve))
    if any(info[k] for k in ("critic_requested","count","visual","target","corrected")):
        return 0
    return max(0,min(available,leases.LIMIT,todo))


def launch(workspace, module, group, key, *, script="worker_v2.py"):
    root = leases.directory(workspace)
    revision = data(workspace/LOCAL/"r41/active.json")
    cmd = [str(Path(revision["path"])/"run"), str(Path(__file__).with_name(script)),
           key, "hpo.score"]
    env = dict(os.environ, OLYMPICS_PYTHON=str(workspace/".venv/bin/python"),
               OLYMPICS_STORAGE="local", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
    if script in ("worker_v2.py","qualification.py") and residual.concurrent(root):
        # Yield CPU and disk priority to the unchanged protected workers.
        cmd=["/usr/bin/chrt","--idle","0","/usr/bin/ionice","-c3",*cmd]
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
            self.verifier = None
            self.holds = 0
            self.stall_since = None
            self.last_todo = None

        def yield_training(self, count):
            # The original allocator still handles protected yield markers.
            self.pool.renew(0,None,time.time(),None)

        def qualification(self, now):
            """The verifier is a counted child, never a scoring worker."""
            from . import qualification as q
            if self.verifier:
                proc,key,who,started=self.verifier
                rc=proc.poll()
                if rc is None:
                    progress=root/"archive/audit-progress.json"
                    last=max(started,progress.stat().st_mtime if progress.exists() else 0)
                    if now-last>900 and leases.live(who):
                        proc.terminate()   # the isolated verifier only
                    return False
                child=self.verifier
                self.verifier=None
                self.active=self.pool.children
                if not q.record_exit(root,child,self.pool,rc):
                    if rc == 75:
                        self.pool.blocked_until=now+15
                        return False
                    q.retry(root,f"Verification child exit {rc}",now)
            if (root/"approved.json").exists() or not (root/"transferred").exists():
                return False
            if (root/"terminal.json").exists() or (root/"protected-only").exists():
                return False
            if now>=scoring_stop(root.parent) or visual_open(workspace,now):
                handover.terminal(root,"Supplementary window closed")
                return False
            if (root/"retry.json").exists() and now<data(root/"retry.json")["after"]:
                return False
            if ((not residual.concurrent(root) and closed(workspace)!=(0,True,True))
                    or (module.LOCAL/"hold").exists() or now<self.pool.blocked_until):
                return False
            residual.authority(workspace)
            if q.successful(root):
                q.authorize(workspace,root)
                return False
            return True

        def after_panel(self, now):
            from . import endpoint as ep, endpoint_control as ec
            # This path is reachable only after a durable zero-occupancy handoff.
            # No panel lease or status may be interpreted as a diagnostic grant.
            if not isinstance(self.pool,ec.Pool):
                require(not self.active and self.verifier is None,"Panel workers outstanding")
                self.pool=ec.Pool(workspace)
                self.active=self.pool.children
            pool=self.pool
            permission,slots,want=None,0,0
            reason="Waiting for post-panel checks"
            try:
                pool.collect()
                permission,want,reason=pool.plan()
            except Exception as exc:
                reason=str(exc)
            # Keep the previous, protected allocation first on every tick, even
            # while the diagnostic is held, unregistered, closed or has failed.
            with self.gate.lock():
                info.clear()
                available=leases.LIMIT-self.allocate(self.gate.demand())
                base=info[module.LOCAL/"grant.json"]
                try:
                    if permission and want:
                        ep.veto(workspace,time.time())
                        require(self.gate.workers()==len(self.active)+len(self.children)+len(self.visual),
                                "Unreconciled physical occupancy")
                        slots=target(grant_view(base,pool.epoch,len(self.active)),
                            max(0,available-leases.MAX_VISUAL),min(ep.LIMIT,want),time.time(),
                            data(module.LOCAL/"status.json"),scoring_stop(root.parent))
                    pool.renew(min(slots,len(self.active)+2),permission,time.time(),
                               lambda k:launch(workspace,module,self.group,k,script="endpoint_worker.py"),
                               protected=leases.LIMIT-available)
                except Exception as exc:
                    reason=str(exc)
                    slots=0
                    try:
                        pool.renew(0,None,time.time(),None)
                    except OSError as io:
                        # Prior leases time out independently. Keep accounting
                        # for live children until they exit, even on write errors.
                        reason=str(io)
                fresh=grant_view(base,pool.epoch,len(self.active))
                for path in info:
                    original(path,fresh)
            # Arena watch expects this exact status before it restores admission.
            # It never depends on the diagnostic's permission, output or health.
            ok=not any((root/k).exists() for k in ("terminal.json","protected-only"))
            atomic(root/"status.json",dict(at=time.time(),registration=scoring.REGISTRATION,
                   mode="presentation" if ok else "protected-only",retired=True,
                   reason="Panel complete" if ok else "Scoring disabled",active=0,residual=0,
                   generic=0,eta=None,stage="full",owner=pool.owner,epoch=pool.epoch))
            if (root/ep.ENTRY).exists():
                try:
                    pool.status(now,reason,slots)
                except Exception as exc:
                    print("Diagnostic status unavailable",exc,flush=True)

        def tick(self):
            from . import qualification as q
            now = time.time()
            if ((root/"panel-drained.json").is_file() and not self.active and not self.verifier
                    or getattr(self.pool,"post_panel",False)):
                self.resources()
                return self.after_panel(now)
            self.pool.reap(now)
            self.resources()
            todo,auth,reason,verify=0,None,"",False
            try:
                verify=self.qualification(now)
                if self.verifier or verify:
                    reason="Isolated verification"
                elif (root/"terminal.json").exists():
                    reason=data(root/"terminal.json")["reason"]
                elif (root/"protected-only").exists():
                    handover.terminal(root,"Protected-only rollback")
                    reason="Protected-only rollback"
                elif not (root/"approved.json").exists():
                    reason="Waiting for verified handover or qualification retry"
                elif now>=scoring_stop(root.parent) or visual_open(workspace,now):
                    handover.terminal(root,"Scoring closed")
                    reason="Scoring closed"
                else:
                    permission=permitted(workspace,root,now)
                    self.pool.approval=sha(root/"approved.json")
                    self.pool.stage=first_batch.stage(workspace,root)
                    todo=remaining(workspace)
                    next_cohort=cohort_remaining(workspace)
                    auth=permission
                    if not todo:
                        from . import endpoint
                        reason="Panel complete"
                        if (root/endpoint.ENTRY).is_file():
                            reason="Panel scored privately, awaiting verified package"
                            prior=data(module.LOCAL/"grant.json")
                            if (not self.active and not prior["supplementary"] and self.gate.workers()==0
                                    and prior.get("epoch")==self.pool.epoch and closed(workspace)==(0,True,True)):
                                endpoint.drain(workspace,self.pool)
                                reason="Panel complete"
                    elif self.pool.stage!="full":
                        reason="First registered batch: "+self.pool.stage
                    if todo!=self.last_todo:
                        self.last_todo=todo
                        self.stall_since=now
                    elif todo and self.stall_since and now-self.stall_since>900 and not self.active:
                        handover.terminal(root,"No committed batch after 15 minutes of retries")
                        auth=None
                        reason="Repeated scoring failure"
                self.holds=0
            except Exception as exc:
                auth,reason=None,str(exc)
                from .endpoint_ledger import contention
                if not contention(exc) and now>=self.pool.blocked_until:
                    self.holds+=1
                    self.pool.blocked_until=now+min(300,15*2**min(self.holds,4))
                    if self.holds>=6:
                        handover.terminal(root,reason)
            with self.gate.lock():
                info.clear()
                available=leases.LIMIT-self.allocate(self.gate.demand())
                base=info[module.LOCAL/"grant.json"]
                count=0
                if verify or (auth and todo):
                    try:
                        require(self.gate.workers()==len(self.active)+len(self.children)+len(self.visual),
                                "Unreconciled worker count")
                        reserve=None
                        if residual.concurrent(root):
                            reserve=residual.headroom(workspace,(v[2] for v in self.children.values()))
                        count=target(grant_view(base,self.pool.epoch,len(self.active)),
                                     available,1 if verify else next_cohort,time.time(),data(module.LOCAL/"status.json"),
                                     scoring_stop(root.parent),reserve=reserve)
                        if not verify and self.pool.stage!="full":
                            count=min(count,1 if self.pool.stage=="trial" else 0)
                    except Exception as exc:
                        reason=str(exc)
                try:
                    # A lack of surplus is neither a retry nor a stalled scorer.
                    if not count or not auth:
                        self.stall_since=now
                    if verify and count and not self.active and not self.verifier:
                        key=uuid.uuid4().hex
                        proc=launch(workspace,module,self.group,key,script="qualification.py")
                        self.verifier=(proc,key,leases.identity(proc.pid),time.time())
                        self.active={key:self.verifier}
                    if self.verifier:
                        proc,key,who,_=self.verifier
                        atomic(root/"verifier.json",dict(token=key,worker=who,owner=self.pool.owner,
                                                       epoch=self.pool.epoch,at=time.time()))
                    else:
                        self.pool.renew(min(count,len(self.active)+2),auth,time.time(),
                                        lambda k:launch(workspace,module,self.group,k),
                                        protected=leases.LIMIT-available)
                except Exception as exc:
                    reason=str(exc)
                    self.pool.renew(0,None,time.time(),None)
                    q.retry(root,reason,time.time())
                fresh=grant_view(base,self.pool.epoch,len(self.active))
                for path in info:
                    original(path,fresh)
            running=sum(1 for _,_,a in self.pool.children.values() if a)
            if not self.previous or self.previous[2]!=running or not running:
                self.previous=(now,todo,running)
            since,earlier,_=self.previous
            eta=now+todo*(now-since)/(earlier-todo) if running and earlier>todo and now-since>60 else None
            atomic(root/"status.json",dict(at=time.time(),registration=scoring.REGISTRATION,
                   mode="presentation" if auth else "protected-only",retired=True,
                   reason=reason,active=len(self.active),residual=count,generic=0,eta=eta,
                   stage=self.pool.stage,owner=self.pool.owner,epoch=self.pool.epoch))

    return Controller()


def serve(workspace):
    # Installed only under exclusive ownership. A crash before handover completion
    # must still service protected work but cannot issue a scoring capability.
    controller=dispatcher(workspace,load(workspace))
    while time.time()<recovery.WINDOW_END:
        controller.tick()
        time.sleep(3)
    controller.yield_training(0)
    while controller.active or controller.children or controller.visual:
        controller.tick()
        time.sleep(3)
