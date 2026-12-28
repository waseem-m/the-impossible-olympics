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

from . import dispatch, handover, leases, recovery, scoring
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
    """Called with the same open file description as the admission fence."""
    if not leases.live(owner):
        return
    if (root/"suspended.json").exists() or (root/"committed").exists():
        if service_owner()==owner:
            transfer()
    else:
        notify(owner,signal.SIGCONT)


def watchdog(owner, fence):
    # Inherit the admission fence so a crash between commitment and takeover
    # cannot admit any legacy work. Only this pipe's writer signals completion.
    os.write(1,b"ready\n")
    if sys.stdin.buffer.read(1)==b"1":
        return
    root = leases.directory(WORKSPACE)
    for attempt in range(3):
        try:
            guard_exit(root,owner,lambda:ctl("restart",UNIT))
            return
        except Exception:
            time.sleep(1)
    # An old process must never escape a committed fence on a manager error.
    if (root/"suspended.json").exists() and leases.live(owner):
        notify(owner,signal.SIGSTOP)
    raise Hold("Handoff needs operator recovery")


class Service:
    def __init__(self, workspace=WORKSPACE):
        self.workspace = workspace
        self.local = workspace/LOCAL
        self.cap = workspace/"rl-distill-hpo-local/capacity"
        self.root = leases.directory(workspace)
        self.queue = workspace/recovery.BASE/"queue.json"
        self.parent = service_owner()
        self.watcher = self.barrier = None
        self.owned_dropin = False
        self.parked = False
        self.path = Path.home()/".config/systemd/user"/(UNIT+".d")/"zzzz-presentation-v2.conf"

    def event(self, phase):
        if phase in ("admission-fenced","generic-drained","recovery-verified"):
            atomic(self.root/"status.json",dict(at=time.time(),active=0,residual=0,
                generic=len(self.group_pids()),reason=phase,registration=scoring.REGISTRATION,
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
        visual = dispatch.visual_open(w,now)
        healthy = (g["healthy"] and not (self.local/"hold").exists() and
                   leases.live(self.parent) and g["pid"]==self.parent[0] and
                   (self.parked or 0<=now-g["at"]<leases.TTL))
        why = handover.decision(remaining, g["corrected"]+g["visual"],
                                g["critic_requested"],g["count"]+g["target"],healthy,
                                sealed,closure,not (self.cap/"sd-finished").exists(),visual)
        if now>=scoring_stop(self.root.parent):
            why = "Presentation verification reserve in force"
        elif not why and now+1800>=scoring_stop(self.root.parent):
            why = "Insufficient time for a verified transition and fallback"
        return dict(owner=self.parent,unfinished=remaining,release=sealed,conditional_closed=closure,
                    visualization_open=visual,workers={k:g[k] for k in
                    ("critic_requested","visual","corrected","generic")},reason=why)

    def eligible(self):
        result = self.probe()
        require(not result["reason"],result["reason"])
        require(not (self.root/"committed").exists() and self.parent==service_owner(),
                "Existing handoff or owner change")
        args = arguments(self.parent[0])
        require(args[1:]==[str(dispatch.source(self.workspace)), "--local",str(self.workspace/"rl-hpo-local"),
                            "--workers","21"], "Unexpected legacy dispatcher")
        require((self.cap/"sd-finished").exists() and not (self.local/"hold").exists(),
                "Upstream work may return")

    def compatibility(self):
        return dispatch.compatible(self.workspace)

    def clearance(self):
        return data(self.root/"clearance.json")

    @contextmanager
    def guard(self):
        if self.barrier is not None:
            # Already exclusively fenced after the final collect.
            yield
        else:
            with (self.cap/"lock").open("rb") as handle:
                fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                yield

    def fence(self):
        pid = self.parent[0]
        path = Path(f"/proc/{pid}/wchan")
        require("nanosleep" in path.read_text(),"Outside legacy post-persist sleep")
        # The forked observer holds an alias of this open file description.
        # No producer requiring this mutex may remain when it becomes a barrier.
        self.barrier = (self.cap/"lock").open("rb")
        fd = self.barrier.fileno()
        self.watcher = subprocess.Popen([sys.executable,"-B","-m",__package__+".activation",
                    "watch",json.dumps(self.parent),str(fd)], cwd=BOOT.parents[1], pass_fds=(fd,),
                    stdin=subprocess.PIPE,stdout=subprocess.PIPE,start_new_session=True)
        require(self.watcher.stdout.readline()==b"ready\n" and "nanosleep" in path.read_text(),
                "Lost transition opportunity")
        notify(self.parent,signal.SIGSTOP)
        self.parked = True
        await_true(lambda: Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()[0]=="T",1)
        group = self.group_pids()
        require(len(group)==data(self.local/"grant.json")["generic"],"Physical occupancy changed")
        members = {}
        for child in group:
            who = leases.identity(child)
            name, marker = classify(self.workspace,arguments(child))
            require(who and leases.live(who) and name not in members, "Uncertain child identity")
            members[name] = dict(identity=who, marker=marker)
        require(group==self.group_pids(), "Membership changed")
        return dict(parent=self.parent,members=members,start=recovery.log_offset(self.workspace),
                    queue=self.queue.stat().st_ino)

    def drain(self, initial):
        for entry in initial["members"].values():
            if entry["marker"]:
                Path(entry["marker"]).touch()
        known = {v["identity"][0] for v in initial["members"].values()}
        def drained():
            running = self.group_pids()
            require(not running-known,"Unexpected new worker")
            return not running and all(not leases.live(v["identity"]) for v in initial["members"].values())
        await_true(drained,180)

    def reconcile(self, initial):
        # The existing loop collects all exits, atomically persists the queue
        # and validates before flock. Keep it at that exact admission boundary.
        fcntl.flock(self.barrier,fcntl.LOCK_EX|fcntl.LOCK_NB)
        notify(self.parent,signal.SIGCONT)
        def collected():
            require(leases.live(self.parent) and not self.group_pids(),"Lost exclusive fence")
            locks = Path("/proc/locks").read_text().splitlines()
            inode = str(os.fstat(self.barrier.fileno()).st_ino)
            return any("-> FLOCK" in line and line.split()[5]==str(self.parent[0])
                       and line.split()[6].endswith(":"+inode) for line in locks)
        await_true(collected,30)
        require(self.queue.stat().st_ino!=initial["queue"],"Missing final queue write")
        self.empty(initial)

    def empty(self, initial):
        require(not self.group_pids(), "Unreconciled ownership")
        recovery.verify_exits(self.workspace,initial["start"],initial["members"])

    def snapshot(self):
        return recovery.snapshot(self.workspace)

    def verify(self, inventory):
        recovery.verify(self.workspace,inventory)

    def stage_fallback(self):
        # Uncommitted wrapper routes to the original exact argv, including on reboot.
        require(not self.path.exists() and not self.path.is_symlink() and
                not self.path.parent.is_symlink() and ctl("show",UNIT,"-p","KillMode","--value")=="control-group",
                "Unexpected service overrides")
        cmd = f'{self.workspace}/rl-hpo/extras/run {BOOT}'
        require(not any(c in cmd for c in "\n%$") and cmd.split()==cmd.split(" ") and len(cmd.split())==2,
                "Unsafe unit paths")
        self.override = ("[Service]\nExecStart=\nExecStart="+cmd+"\n").encode()
        atomic(self.path,self.override)
        self.owned_dropin = True
        sync_directory(self.path.parent)
        ctl("daemon-reload")
        require(cmd in ctl("show",UNIT,"-p","ExecStart","--value"),"Fallback not installed")
        atomic(self.root/"protected-only",dict(reason="Ownership verification",at=time.time()))

    def finish_watch(self):
        if self.watcher is not None:
            self.watcher.communicate(b"1",timeout=5)
            self.watcher = None
        if self.barrier is not None:
            self.barrier.close()
            self.barrier = None

    def abandon(self):
        # A precommit rollback can only restore the unchanged original service.
        if self.parked and leases.live(self.parent):
            notify(self.parent,signal.SIGCONT)
        self.finish_watch()
        if self.owned_dropin and self.path.read_bytes()==self.override:
            self.path.unlink()
            ctl("daemon-reload")

    def transfer(self):
        sync_directory(self.root)
        atomic(self.root/"committed",b"v2\n")
        sync_directory(self.root)
        require(self.path.read_bytes()==self.override and not self.group_pids(),"Lost takeover safety")
        ctl("restart",UNIT)
        await_true(lambda:not leases.live(self.parent),15)
        self.finish_watch()

    def protect(self):
        if self.watcher and leases.live(self.parent):
            self.transfer()

    def verify_owner(self):
        def ready():
            p = self.root/"status.json"
            if not p.exists():
                return False
            state = data(p)
            return (state["mode"]=="protected-only" and state.get("owner")==service_owner()
                    and state.get("owner") and state["owner"]!=self.parent
                    and state["generic"]==state["active"]==0 and
                    data(self.local/"grant.json").get("epoch")==state.get("epoch"))
        await_true(ready,30)

    def enable(self, binding):
        self.verify_owner()
        require(digest(binding)==data(self.root/"suspended.json")["implementation"],
                "Lost approval")
        atomic(self.root/"approved.json",binding)
        (self.root/"protected-only").unlink()
        sync_directory(self.root)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["probe","activate","rollback","watch"],default="probe",nargs="?")
    parser.add_argument("internal",nargs="*")
    args = parser.parse_args()
    if args.action=="watch":
        require(len(args.internal)==2 and os.fstat(int(args.internal[1])).st_ino==
                (WORKSPACE/"rl-distill-hpo-local/capacity/lock").stat().st_ino and
                json.loads(args.internal[0])==service_owner(), "No inherited fence")
        return watchdog(json.loads(args.internal[0]),int(args.internal[1]))
    service = Service()
    if args.action=="probe":
        print(json.dumps(service.probe(),indent=2))
    elif args.action=="rollback":
        handover.Transaction(service).rollback("Operator protected-only rollback")
    else:
        require(not (service.root/"suspended.json").exists(), "Already committed")
        handover.Transaction(service).transition()


if __name__=="__main__":
    main()
