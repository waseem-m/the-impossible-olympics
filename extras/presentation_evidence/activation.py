"""Linux service adapter. Default command is a read-only preflight.

The deployed backfill process has one admission mutex for *all* work. Only
after every producer of protected work is closed can this old executable be
fenced. Never park a busy or merely momentarily idle protected dispatcher.
"""
from contextlib import contextmanager
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from . import dispatch, handover, leases, recovery, scoring, queue_proof
from .freeze import scoring_stop
from .safety import LOCAL, Hold, atomic, data, digest, require, sha

UNIT = "impossible-olympics-hpo.service"
BOOT = Path(__file__).resolve().with_name("boot_v2.py")
WORKSPACE = BOOT.parents[3]


def ctl(*args):
    return subprocess.check_output(["systemctl","--user",*args],text=True,timeout=30).strip()


def service_owner():
    return leases.identity(int(ctl("show",UNIT,"--property=MainPID","--value")))


def arguments(pid):
    return [os.fsdecode(v) for v in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0") if v]


def classify(workspace, argv):
    base = (workspace/recovery.BASE).resolve()
    if len(argv)==7 and argv[1:3]==["-m","hpo.fit"]:
        folder = Path(argv[3]).resolve()
        require(folder.parent==base/"runs" and argv[4].isdigit(), "Foreign training")
        name = "fit-"+folder.name+"-"+argv[4]
        marker = workspace/"rl-distill-hpo-local/capacity/yield"/name
        require(marker==Path(argv[6]) and not marker.is_symlink(), "Foreign marker")
        return name, str(marker)
    if len(argv)==5 and argv[1:3]==["-m","hpo.score"]:
        source = Path(argv[3]).resolve()
        require(source.parent==base/"requests" and source.suffix==".json" and
                Path(argv[4]).resolve().is_relative_to(base), "Foreign evaluation")
        return source.stem, None
    raise Hold("Unexpected child, protected work or ambiguous ownership")


def notify(owner, sig):
    """Pin the target to its generation even across a PID recycling race."""
    with os.fdopen(os.pidfd_open(owner[0]),"rb",buffering=0) as fd:
        require(leases.live(owner), "Owner changed")
        signal.pidfd_send_signal(fd.fileno(),sig)


def await_true(predicate, seconds):
    deadline = time.monotonic()+seconds
    while not predicate():
        require(time.monotonic()<deadline, "Timed out waiting for verified transition")
        time.sleep(.03)


def sync_directory(path):
    fd = os.open(path,os.O_DIRECTORY|os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def guard_exit(root, owner, transfer):
    """Return true only when this observer can safely release its inherited fd."""
    if not leases.live(owner):
        return True  # The pinned generation exited. Never signal its successor.
    if service_owner()!=owner:
        return False  # MainPID=0 or a mismatch does not prove the old owner exited.
    if (root/"retired.json").exists():
        transfer()
    elif (root/"drain.json").exists():
        notify(owner, signal.SIGSTOP)
    else:
        # No durable drain intent. The legacy loop may resume.
        notify(owner, signal.SIGCONT)
        return True
    # A successful signal syscall alone does not establish the stop. Validate
    # both generation and stop again after the potentially slow manager query.
    return not leases.live(owner) or (stopped(owner) and service_owner()==owner and stopped(owner))


def stopped(owner):
    return leases.live(owner) and Path(f"/proc/{owner[0]}/stat").read_text().rsplit(")",1)[1].split()[0]=="T"


def watchdog(owner, fence):
    os.write(1,b"ready\n")
    if sys.stdin.buffer.read(1)==b"1":
        return
    # On EOF this process can hold the only remaining alias of the locked
    # description. All manager lookups, including the first, must be retryable.
    delay=.1
    while True:
        try:
            if guard_exit(leases.directory(WORKSPACE),owner,lambda: notify(owner,signal.SIGSTOP)):
                return
        except (OSError,Hold,subprocess.SubprocessError,ValueError,IndexError):
            pass
        time.sleep(delay)
        delay=min(1.,delay*2)


class Service:
    def __init__(self, workspace=WORKSPACE):
        self.workspace = workspace
        self.local = workspace/LOCAL
        self.cap = workspace/"rl-distill-hpo-local/capacity"
        self.root = leases.directory(workspace)
        self.queue = workspace/recovery.BASE/"queue.json"
        self.parent = service_owner()
        self.watcher = self.barrier = None
        self.parked = False
        self.path = Path.home()/".config/systemd/user"/(UNIT+".d")/"zzzz-presentation-v2.conf"

    def event(self, phase):
        if phase in ("admission-fenced","generic-drained","recovery-verified"):
            atomic(self.root/"status.json",dict(at=time.time(),active=0,residual=0,
                generic=len(self.group_pids()) if self.parent else 0,reason=phase,registration=scoring.REGISTRATION,
                mode="draining" if phase=="admission-fenced" else "recovering"))

    def group_pids(self):
        group = Path((self.cap/"generic-cgroup").read_text().strip())
        require(group.name==UNIT and group.is_relative_to("/sys/fs/cgroup"), "Unexpected cgroup")
        pids = {int(pid) for pid in (group/"cgroup.procs").read_text().split()}
        require(self.parent[0] in pids,"Parent not in original cgroup")
        return pids-{self.parent[0]}

    def probe(self):
        w = self.workspace
        now = time.time()
        g = data(self.local/"grant.json")
        remaining,sealed,closure = dispatch.closed(w)
        retired = (self.root/"retired.json").exists()
        visual = dispatch.visual_open(w,now)
        draining = (self.root/"drain.json").exists()
        healthy = (g["healthy"] and not (self.local/"hold").exists() and
                   leases.live(self.parent) and g["pid"]==self.parent[0] and
                   (self.parked or draining or 0<=now-g["at"]<leases.TTL))
        # A released Arena is allowed to stay *open*. Never park its dispatcher
        # with outstanding demand, or start a long drain during its return.
        why = handover.decision(remaining,g["corrected"]+g["visual"],
                g["critic_requested"],g["count"]+g["target"],healthy,sealed,closure,
                not (self.cap/"sd-finished").exists(),False)
        if retired:
            why = "Generic retired"
        return dict(owner=self.parent,unfinished=remaining,release=sealed,conditional_closed=closure,
                    retired=retired,visualization_open=visual,scoring_closed=now>=scoring_stop(self.root.parent),
                    workers={k:g[k] for k in ("critic_requested","visual","corrected","generic")},reason=why)

    def eligible(self):
        result = self.probe()
        require(not result["reason"],result["reason"])
        require(self.parent==service_owner() and self.parent, "Dispatcher owner changed")
        require(arguments(self.parent[0])[1:]==[str(dispatch.source(self.workspace)), "--local",
            str(self.workspace/"rl-hpo-local"),"--workers","21"], "Unexpected legacy dispatcher")
        if not (self.root/"drain.json").exists():
            if result["visualization_open"]:
                from contextlib import closing
                from .safety import readonly
                with closing(readonly(self.workspace/"rl-population-local/board.sqlite")) as db:
                    require(not db.execute("""SELECT 1 FROM jobs WHERE status IN ('pending','busy')
                      AND EXISTS(SELECT 1 FROM refs WHERE job=jobs.id) LIMIT 1""").fetchone(),
                            "Waiting for active Arena demand")
            # When the Arena returns, only use a short empty boundary. A long
            # drain must have enough time for historical score durations.
            now=time.time()
            if result["visualization_open"] or now+1800>=scoring_stop(self.root.parent):
                require(not self.group_pids(),"Waiting for a short late retirement boundary")

    @contextmanager
    def guard(self):
        if self.barrier is not None:
            # Already exclusively fenced after the final collect.
            yield
        else:
            with (self.cap/"lock").open("rb") as handle:
                fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                yield

    def arm_watch(self):
        self.barrier = (self.cap/"lock").open("rb")
        fd = self.barrier.fileno()
        self.watcher = subprocess.Popen([sys.executable,"-B","-m",__package__+".activation",
                    "watch",json.dumps(self.parent),str(fd)], cwd=BOOT.parents[1], pass_fds=(fd,),
                    stdin=subprocess.PIPE,stdout=subprocess.PIPE,start_new_session=True)
        # Before any signal, recheck ownership in the controller. A lookup
        # failure here aborts the attempt while the controller still owns its fd.
        require(self.watcher.stdout.readline()==b"ready\n" and service_owner()==self.parent,
                "Missing independent drain watchdog or changed dispatcher")

    def fence(self):
        pid = self.parent[0]
        path = Path(f"/proc/{pid}/wchan")
        require("nanosleep" in path.read_text(),"Outside legacy post-persist sleep")
        self.arm_watch()
        require("nanosleep" in path.read_text(),"Lost transition opportunity")
        notify(self.parent,signal.SIGSTOP)
        self.parked = True
        await_true(lambda: stopped(self.parent),2)
        group = self.group_pids()
        # grant.generic was measured *before* the launches on the last tick.
        # A zombie absent from cgroup.procs may still have an uncollected exit.
        children = Path(f"/proc/{pid}/task/{pid}/children")
        require(len(group)<=leases.LIMIT and group==set(map(int,children.read_text().split())),
                "Uncollected process or changed membership")
        members = {}
        for child in group:
            who = leases.identity(child)
            name, marker = classify(self.workspace,arguments(child))
            require(who and leases.live(who) and name not in members, "Uncertain child identity")
            members[name] = dict(identity=who, marker=marker)
        require(group==self.group_pids(),"Membership changed")
        log = self.workspace/recovery.LOG
        return dict(parent=self.parent,members=members,start=recovery.log_offset(self.workspace),
                    log_sha=sha(log),at=time.time())

    def recover_fence(self,initial):
        require(self.parent==initial["parent"] and stopped(self.parent),"Drain ownership unresolved")
        self.arm_watch()
        self.parked=True

    def drain(self, initial):
        for entry in initial["members"].values():
            if entry["marker"] and leases.live(entry["identity"]):
                Path(entry["marker"]).touch()
        known = {v["identity"][0]:v["identity"] for v in initial["members"].values()}
        since = beat = time.monotonic()
        observed={}
        while True:
            running = self.group_pids()
            require(running<=known.keys() and all(leases.live(known[p]) for p in running),
                    "Unexpected worker generation")
            if not running and not any(map(leases.live,known.values())):
                return
            if time.monotonic()-beat>10:
                self.event("admission-fenced")
                try:
                    current={p:Path(f"/proc/{p}/stat").read_text().rsplit(")",1)[1].split()[11:13]
                             for p in running}
                    if observed!=current:
                        observed=current
                        since=time.monotonic()
                except FileNotFoundError:
                    pass # an exit racing the read will be reconciled next tick
                beat=time.monotonic()
            if time.monotonic()-since>=900:
                # Never kill a slow worker or free its slot on a wall timeout.
                print("Drain extended, waiting for verified physical exits",sorted(running),flush=True)
                since=time.monotonic()
            time.sleep(.2)

    def reconcile(self, initial):
        # No admissions can occur between the two final saves and the transfer.
        fcntl.flock(self.barrier,fcntl.LOCK_EX|fcntl.LOCK_NB)
        proof = None
        try:
            try:
                proof=queue_proof.QueueProof(self.queue)
            except (OSError,Hold) as error:
                # The queue still needs its actual final flush. Lost proof can
                # retire a generic owner but can never authorize science.
                handover.terminal(self.root, str(error))
            handover.durable(self.root/"collecting.json",dict(parent=self.parent,at=time.time()))
            notify(self.parent,signal.SIGCONT)
            def collected():
                require(leases.live(self.parent) and not self.group_pids(),"Lost exclusive fence")
                inode = str(os.fstat(self.barrier.fileno()).st_ino)
                return any("-> FLOCK" in line and line.split()[5]==str(self.parent[0])
                           and line.split()[6].endswith(":"+inode)
                           for line in Path("/proc/locks").read_text().splitlines())
            await_true(collected,90)
            try:
                self.empty(initial)
                require(proof is not None,"Absent persistence proof")
                return proof.verify()
            except (Hold,OSError) as error:
                require(collected(),"Lost exclusive owner during reconciliation")
                handover.terminal(self.root,"Unverified final collection: "+str(error))
                return {"proof":"unreconciled","error":str(error)}
        finally:
            if proof is not None:
                proof.close()

    def empty(self, initial):
        require(not self.group_pids(), "Unreconciled ownership")
        self.verify_log(initial)

    def verify_log(self,initial):
        with (self.workspace/recovery.LOG).open("rb") as f:
            import hashlib
            require(hashlib.sha256(f.read(initial["start"])).hexdigest()==initial["log_sha"],
                    "Replaced exit log prefix")
        recovery.verify_exits(self.workspace,initial["start"],initial["members"].keys())

    def stage_fallback(self):
        # Only installed after verified closure. Every future start is now
        # permanently incapable of generic admission, regardless of scoring.
        require(not self.path.is_symlink() and not self.path.parent.is_symlink() and
                ctl("show",UNIT,"-p","KillMode","--value")=="control-group","Unexpected service overrides")
        cmd = f'{self.workspace}/rl-hpo/extras/run {BOOT}'
        require(not any(c in cmd for c in "\n%$") and len(cmd.split())==2,"Unsafe unit paths")
        self.override = ("[Service]\nExecStart=\nExecStart="+cmd+"\n").encode()
        if not self.path.exists():
            handover.durable(self.path,self.override)
        require(self.path.read_bytes()==self.override, "Foreign service override")
        if cmd not in ctl("show",UNIT,"-p","ExecStart","--value"):
            ctl("daemon-reload")
        require(cmd in ctl("show",UNIT,"-p","ExecStart","--value"),"Protected entry unavailable")

    def finish_watch(self):
        if self.watcher is not None:
            self.watcher.communicate(b"1",timeout=5)
            self.watcher = None
        if self.barrier is not None:
            self.barrier.close()
            self.barrier = None

    def abandon(self):
        # With a durable intent the next tick resumes the drain. Never release
        # the flock with a legacy owner still able to admit jobs.
        if self.parked and leases.live(self.parent):
            if (self.root/"drain.json").exists():
                notify(self.parent,signal.SIGSTOP)
                await_true(lambda:stopped(self.parent) or not leases.live(self.parent),3)
            else:
                notify(self.parent,signal.SIGCONT)
        self.finish_watch()

    def commit(self, initial, proof):
        handover.durable(self.root/"retired.json",dict(
            at=time.time(),legacy=self.parent,inventory=digest(initial),persistence=proof,
            log_sha=sha(self.workspace/recovery.LOG),registration=scoring.REGISTRATION))
        self.event("generic-drained")

    def inactive(self):
        # A natural exit cannot produce a witnessed two-save proof. Never
        # pretend it did, or start the legacy service just to force one.
        state=ctl("show",UNIT,"-p","ActiveState","--value")
        require(state in ("inactive","failed") and not service_owner(),"Manager restart pending")
        group=Path((self.cap/"generic-cgroup").read_text().strip())
        require(group.name==UNIT and group.is_relative_to("/sys/fs/cgroup") and
                (not group.exists() or not (group/"cgroup.procs").read_text().split()),"Orphan children")
        with (self.workspace/"rl-hpo-local/runner.lock").open("rb") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            self.stage_fallback()
            require(not service_owner() and ctl("show",UNIT,"-p","ActiveState","--value")
                    in ("inactive","failed"),"Owner appeared during inactive transition")
            if not (self.root/"retired.json").exists():
                history=self.root/"drain.json"
                initial=data(history) if history.exists() else {}
                try:
                    if initial:
                        self.verify_log(initial)
                    proof=queue_proof.stable_queue(self.queue)
                except (Hold,ValueError,OSError,KeyError) as exc:
                    proof={"proof":"unreconciled"}
                    handover.terminal(self.root,"Inactive retirement: "+str(exc))
                self.commit(initial,proof)
        return self.finish_retired()

    def finish_retired(self):
        # A service restart is allowed exactly once, with the verified empty
        # legacy owner. Do not restart a new owner or its Arena workers.
        record=data(self.root/"retired.json")
        owner=service_owner()
        require(self.path.is_file() and str(BOOT) in ctl("show",UNIT,"-p","ExecStart","--value"),
                "Installed protected entry missing")
        if owner and owner==record["legacy"]:
            require(owner==self.parent and not self.group_pids() and
                    (self.parked or stopped(owner)), "Unsafe ownership transfer")
            ctl("restart",UNIT)
            await_true(lambda:not leases.live(owner),15)
        elif not owner and time.time()<recovery.WINDOW_END:
            require(ctl("show",UNIT,"-p","ActiveState","--value") in ("failed","inactive"),
                    "Owner still starting")
            ctl("start",UNIT)
        self.finish_watch()
        if time.time()<recovery.WINDOW_END:
            def ready():
                p=self.root/"status.json"
                if not p.exists():return False
                state=data(p)
                return (state.get("owner")==service_owner() and state.get("owner")
                        and state["owner"]!=record["legacy"] and state["generic"]==0
                        and data(self.local/"grant.json").get("epoch")==state.get("epoch"))
            await_true(ready,45)
        handover.checkpoint(self.root,"ownership-transferred",owner=service_owner())
        handover.durable(self.root/"transferred",dict(at=time.time(),retired=sha(self.root/"retired.json")))
        return True


def adopt_protected(service):
    from . import qualification, residual
    w,root = service.workspace, service.root
    req = data(root/"residual-request.json")
    require(req == dict(mode=residual.MODE, tests=qualification.verified_tests(w,root),
                        registration=scoring.REGISTRATION, delivery=handover.delivery(w)),
            "Unverified residual request")
    require((service.cap/"sd-finished").is_file() and not (root/"drain.json").exists()
            and not (service.local/"hold").exists() and not (root/"terminal.json").exists()
            and not (root/"protected-only").exists() and not dispatch.visual_open(w,time.time()),
            "Residual admission withheld")
    log = root.parent/"stop-generic-20261229"
    initial,prior = data(log/"initial.json"),data(log/"queue-proof.json")
    proof=queue_proof.stable_queue(service.queue)
    service.verify_log(initial)
    require(not leases.live(initial["parent"]) and prior["log_sha"]==sha(w/recovery.LOG)
            and prior["proof"]["proof"]=="live" and prior["proof"]["directory_synced"]
            and all(prior["proof"][k]==proof[k] for k in ("queue_sha","registration_sha")),
            "Retirement proof changed")
    grant=data(service.local/"grant.json")
    require(service.parent==service_owner() and BOOT.as_posix() in arguments(service.parent[0])
            and str(BOOT) in ctl("show",UNIT,"-p","ExecStart","--value")
            and grant["pid"]==service.parent[0] and grant.get("epoch")
            and grant["generic"]==grant["generic_budget"]==grant["supplementary"]==0
            and 0<=time.time()-grant["at"]<leases.TTL, "Waiting for exclusive protected owner")
    handover.durable(root/"retired.json",dict(mode=residual.MODE,at=time.time(),
        legacy=initial["parent"],inventory=digest(initial),persistence=proof,
        log_sha=prior["log_sha"],registration=scoring.REGISTRATION))
    return service.finish_retired()


def monitor(service):
    root=service.root
    if (root/"transferred").exists():
        return "retired"
    from .qualification import verified_tests
    if (root/"retired.json").exists():
        verified_tests(service.workspace,root)
        return service.finish_retired()
    # Close a campaign that naturally stopped at the operational deadline
    # without granting new scoring permissions or claiming science completed.
    if not service.parent and time.time()>=recovery.WINDOW_END:
        verified_tests(service.workspace,root)
        handover.terminal(root,"Legacy execution window closed")
        return service.inactive()
    # An already protected dispatcher cannot generate generic work. Check its
    # actual identity and the previous retirement receipts before adopting it.
    if (service.parent and (root/"residual-request.json").is_file()
            and BOOT.as_posix() in arguments(service.parent[0])):
        return adopt_protected(service)
    if dispatch.closed(service.workspace)!=(0,True,True):
        return "mandatory work pending"
    verified_tests(service.workspace,root)
    handover.release(service.workspace)
    if not service.parent:
        require((service.cap/"sd-finished").exists(),"Shared coordinator pending")
        return service.inactive()
    if BOOT.as_posix() in arguments(service.parent[0]):
        # A natural service restart after the protected drop-in was installed.
        # The new controller owns no generic writer and cannot prove the old exit.
        grant=data(service.local/"grant.json")
        require(grant["pid"]==service.parent[0] and grant.get("epoch") and
                not (grant["generic"] or grant["generic_budget"]) and
                time.time()-grant["at"]<leases.TTL, "Waiting for exclusive protected owner")
        service.parent=None
        try:
            require(not (root/"drain.json").exists(),"Interrupted drain after service exit")
            proof=queue_proof.stable_queue(service.queue)
        except Hold as exc:
            handover.terminal(root,str(exc))
            proof={"proof":"unreconciled"}
        service.commit({},proof)
        return service.finish_retired()
    return handover.Transaction(service).transition()


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["probe","tick","rollback","watch"],default="probe",nargs="?")
    parser.add_argument("internal",nargs="*")
    args = parser.parse_args()
    if args.action=="watch":
        require(len(args.internal)==2 and os.path.samestat(os.fstat(int(args.internal[1])),
                (WORKSPACE/"rl-distill-hpo-local/capacity/lock").stat()) and
                leases.live(json.loads(args.internal[0])), "No inherited fence or live owner")
        return watchdog(json.loads(args.internal[0]),int(args.internal[1]))
    service = Service()
    if args.action=="probe":
        print(json.dumps(service.probe(),indent=2))
    elif args.action=="rollback":
        require((service.root/"retired.json").exists(),"No retiree")
        handover.terminal(service.root,"Operator protected-only rollback")
    else:
        with (service.root/"monitor.lock").open("a") as handle:
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:
                result=monitor(service)
            except (OSError,Hold,subprocess.SubprocessError,ValueError,KeyError) as exc:
                result="waiting: "+str(exc)
            atomic(service.root/"monitor.json",dict(at=time.time(),result=result,owner=service.parent))
            print(result)


if __name__=="__main__":
    main()
