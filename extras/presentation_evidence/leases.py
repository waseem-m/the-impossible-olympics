"""Private v2 grants. A grant is a short lived capability of one live child.

The existing shared dispatcher is the only place that may issue one. Neither
a stale capacity file nor a free CPU is a lease. This module writes no official
ledger, admission, recovery or demand records.
"""
from contextlib import closing
from pathlib import Path
import os
import re
import shutil
import time
import uuid

from .safety import (LOCAL, atomic, data, readonly, require,
                     sha, digest, _binding)

LIMIT = 21
TTL = 15
GIB = 1 << 30
MAX_VISUAL = 8
MAX_AGE = 600
RESERVE = 250 << 20
VERSION = "presentation-execution-v2"
TOKEN = re.compile(r"[0-9a-f]{32}\Z")


def directory(workspace):
    top = workspace / "rl-presentation-local"
    out = top / "execution-v2"
    require(not top.is_symlink() and not out.is_symlink() and
            not (out/"owners").is_symlink(), "Execution root changed")
    return out


def identity(pid):
    """Reject recycled PIDs, exited and zombie processes, including after reboot."""
    try:
        pid = int(pid)
        if pid <= 1:
            return None
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        if stat[0] in ("Z", "X"):
            return None
        return [pid, stat[19], Path("/proc/sys/kernel/random/boot_id").read_text().strip()]
    except (FileNotFoundError, ProcessLookupError):
        return None


def live(pair):
    return bool(pair) and identity(pair[0]) == pair


def bounds(grant, status, now, stop, shared, linux):
    """Apply the original independent risk vetoes with a distinct residual pool."""
    require(0 <= now - grant["at"] < TTL and 0 <= now - status["at"] < MAX_AGE,
            "Stale scheduling information")
    require(now < stop and status["health"] and not status["blocked"]
            and grant["healthy"], "Scoring held")
    require(status["slower"]["all"] <= 1798603200 or status["phase"] == "mandatory studies verified",
            "Mandatory deadline threatened")
    require(grant["generic"] == grant["generic_budget"] == 0, "Generic admission not fenced")
    usage = grant["usage"]
    require((usage["memory"] or 0) >= 8*GIB and usage["temperature"] < 91, "Resource pressure")
    counts = [grant[k] for k in ("critic_requested","visual","corrected","supplementary")]
    require(all(type(n) is int and 0 <= n <= LIMIT for n in counts) and sum(counts) <= LIMIT,
            "Combined worker ceiling")
    require(shared > 25*GIB + max(21*(GIB//8),usage["projected"]) + 3*GIB//2 + 2*GIB + RESERVE
            and linux > 21*GIB + 21*(GIB//8) + 2*GIB + RESERVE, "Storage protection")


def production_check(workspace, state, now):
    from .freeze import scoring_stop
    local = workspace / LOCAL
    grant = data(local/"grant.json")
    require(grant["pid"] == state["owner"][0] and grant["epoch"] == state["epoch"]
            and not (local/"hold").exists(), "Dispatcher change or hold")
    require(grant["supplementary"] == len(state["leases"]), "Inconsistent physical accounting")
    shared = Path("/mnt/shared")
    require(shared.is_mount(), "Mount unavailable")
    bounds(grant, data(local/"status.json"), now, scoring_stop(workspace/"rl-presentation-local"),
           shutil.disk_usage(shared).free, shutil.disk_usage(workspace).free)
    permission = data(local/"r41/status41.json")
    require(0 <= now-permission["at"] < MAX_AGE and not permission.get("failure")
            and not permission.get("disarmed") and permission.get("science")
            and list(_binding(local) or ()) == state["permission"]
            and permission["science"] == state["permission"][1], "Permission unavailable")
    control = directory(workspace)
    from . import residual
    if residual.concurrent(control):
        auth = residual.authority(workspace)
        require([auth["build"],auth["science"]]==state["permission"]
                and auth==data(control/"clearance.json")["release"]
                and residual.room(grant)>0, "Residual authority revoked")
    require(not (control/"protected-only").exists() and not (control/"terminal.json").exists() and
            sha(control/"approved.json")==state["approval"], "Lease revoked")


def stale_tokens(workspace):
    path = workspace/"rl-presentation-local/supplement/work.sqlite"
    with closing(readonly(path)) as conn:
        return [q[0] for q in conn.execute("SELECT token FROM batches WHERE status='running'")]


def scope(root, stage, registration, approval):
    require(stage in ("trial", "full"), "Unauthorized lease stage")
    path = root/("first-trial.json" if stage == "trial" else "first-verified.json")
    doc = data(path)
    require(doc["registration"] == registration and doc["approval"] == approval
            and not (stage == "trial" and (root/"first-verified.json").exists()),
            "Stale scoring scope")
    return doc


class Lease:
    def __init__(self, workspace, token):
        require(TOKEN.fullmatch(token), "Malformed lease")
        self.workspace, self.token = workspace, token
        self.root = directory(workspace)
        state = data(self.root/"leases.json")
        self.registration = state["registration"]
        self.epoch = state["epoch"]
        self.stage = state["stage"]
        self.scope = state["scope"]
        self.approval = state["approval"]
        self.limit = None
        self.who = identity(os.getpid())
        self.validate()

    def validate(self):
        state = data(self.root/"leases.json")
        now = time.time()
        require(state["version"] == VERSION and state["mode"] == "presentation"
                and state["epoch"] == self.epoch and state["registration"] == self.registration
                and 0 <= now-state["at"] < TTL and live(state["owner"]), "Expired grant")
        job = state["leases"].get(self.token)
        require(job and job["active"] and job["worker"] == self.who and live(self.who)
                and len(state["leases"]) <= LIMIT, "No active slot for this process")
        require((state["stage"], state["scope"], state["approval"]) ==
                (self.stage, self.scope, self.approval), "Changed lease scope")
        proof = scope(self.root, self.stage, self.registration, self.approval)
        require(digest(proof) == self.scope, "Changed authorization proof")
        if self.stage == "trial":
            require(len(state["leases"]) == 1, "Concurrent trial lease")
            self.limit = proof["batch"]
        production_check(self.workspace, state, now)

    def allow(self, batch):
        require(self.limit is None or self.limit == batch, "Outside restricted first batch")

    def bind(self, token, batch):
        self.allow(batch)
        self.validate()
        require(TOKEN.fullmatch(token), "Malformed batch token")
        path = self.root/"owners"/(token+".json")
        require(not path.exists(), "Token already owned")
        atomic(path, dict(epoch=self.epoch, registration=self.registration, token=token,
                          lease=self.token, worker=self.who, approval=self.approval,
                          batch=batch, stage=self.stage, scope=self.scope))
        self.validate()

    def verify_released(self, token):
        self.validate()
        require(TOKEN.fullmatch(token), "Malformed batch token")
        previous = data(self.root/"owners"/(token+".json"))
        state = data(self.root/"leases.json")
        self.allow(previous["batch"])
        require(previous["registration"]==self.registration and previous["token"]==token and
                previous["approval"]==self.approval and previous["scope"]==self.scope and
                previous["lease"] not in state["leases"] and not live(previous["worker"]),
                "Previous worker not reconciled")


class Pool:
    """Only called by the dispatcher under the original admission mutex.

    Physical occupancy includes revoked and unresponsive processes until reap.
    No retry on the protected board. Workers are one-thread, one lease each.
    """
    def __init__(self, workspace, registration, approval):
        self.root = directory(workspace)
        self.workspace = workspace
        self.registration = registration
        self.approval = approval
        self.stage = "trial"
        self.scope = None
        self.epoch = uuid.uuid4().hex
        self.owner = identity(os.getpid())
        self.children = {}
        self.blocked_until = 0.
        self.failures = 0
        self.last = {}
        self.hung = set()

    def reap(self, now):
        for key,(proc,who,_) in list(self.children.items()):
            rc = proc.poll()
            if rc is None or live(who):
                continue
            del self.children[key]
            self.last.pop(key,None)
            if rc and rc != 75:
                self.failures += 1
                self.blocked_until = now + 60
                if self.failures >= 3:
                    atomic(self.root/"protected-only", {"reason":"scoring errors","at":now})
            elif rc == 75:
                self.blocked_until = max(self.blocked_until,now+10)

    def scope_digest(self):
        return digest(scope(self.root, self.stage, self.registration, self.approval))

    def renew(self, target, permission, now, launch, *, protected=0):
        require(type(target) is int and 0 <= target <= LIMIT-protected, "Oversubscribed lease")
        if now < self.blocked_until:
            target = min(target,len(self.children))
        if (self.root/"protected-only").exists() or not permission:
            target = 0
        if self.stage == "drain":
            target = 0
        if target:
            self.scope = self.scope_digest()
            if self.stage == "trial":
                target = min(target, 1)
        # Never give a revoked slot back to the same worker.
        for j,(token,(proc,who,enabled)) in enumerate(self.children.items()):
            marker = self.root/"beats"/token
            when = marker.stat().st_mtime if marker.exists() else 0
            self.last[token] = max(self.last.get(token,now),when)
            if now-self.last[token] > 180:
                if token not in self.hung:
                    self.hung.add(token)
                    self.last[token] = now
                    enabled = False
                elif live(who):
                    # Only terminate a stuck optional child which lost its lease
                    # more than 3 minutes ago. Keep counting it through exit.
                    proc.terminate()
            self.children[token] = (proc,who,enabled and j<target)
        while len(self.children) < target:
            key = uuid.uuid4().hex
            proc = launch(key)
            who = identity(proc.pid)
            self.children[key] = (proc,who,bool(who))
            self.last[key] = now
            if not who:
                break
        self.publish(permission,now)

    def publish(self, permission, now):
        grants = {t:dict(worker=w,active=a) for t,(_,w,a) in self.children.items()}
        atomic(self.root/"leases.json",dict(version=VERSION,epoch=self.epoch,owner=self.owner,
              at=now,mode="presentation" if any(x["active"] for x in grants.values()) else "protected-only",
              stage=self.stage,scope=self.scope,permission=permission,approval=self.approval,
              registration=self.registration,leases=grants))
