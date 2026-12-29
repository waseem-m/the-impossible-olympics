"""Irreversible generic retirement. Supplementary permission is a later transaction."""
from contextlib import closing
import hashlib
import os
import time

from .safety import LOCAL, VERSION, atomic, data, digest, readonly, require, sha


def durable(path, doc):
    atomic(path, doc)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def checkpoint(root, phase, **payload):
    record = dict(at=time.time(), phase=phase, **payload)
    durable(root/"journal"/(str(time.time_ns())+"-"+phase+".json"),record)
    durable(root/"transition.json",record)
    return record


def delivery(workspace):
    """Verify the independent publisher's authorization. Never issue one here."""
    local = workspace/LOCAL
    gates = local/"r41"
    status = data(gates/"status41.json")
    delivery = data(gates/"delivery.json")
    build = sha(gates/"active.json")
    require(0 <= time.time()-status["at"] < 600 and not status.get("failure")
            and not status.get("disarmed") and status["matrix"] and not status["pending"]
            and set(status["passed"]) == set(delivery["results"]) == {f"G{i}" for i in range(1,11)}
            and build == delivery["build"]
            and digest([build,delivery["results"]]) == delivery["permit"] == status["delivery"]
            and status["science"], "Release gates unavailable")
    with closing(readonly(local/"work.sqlite")) as db:
        require(db.execute("SELECT science,matrix,delivery FROM r41_permit WHERE k=1").fetchone()
                == (status["science"],status["matrix"],status["delivery"]), "Release revoked")
    return dict(build=build, delivery=status["delivery"], matrix=status["matrix"], science=status["science"])


def release(workspace):
    """Only the verified official package unlocks publication or the endpoint study."""
    local = workspace/LOCAL
    verified = delivery(workspace)
    build = verified["build"]
    authority = data(local/"release-authority.json")
    require(build == authority["build"],"Different release build")
    with closing(readonly(local/"work.sqlite")) as db:
        require(db.execute("SELECT science,matrix,delivery FROM r41_permit WHERE k=1").fetchone()
                == tuple(verified[k] for k in ("science","matrix","delivery")), "Release revoked")
        token, expected = db.execute(
            "SELECT token,receipt FROM task WHERE id='review/package' AND status='done'").fetchone()
    path = local/"receipts"/(hashlib.sha256(b"review/package").hexdigest()+".json")
    doc = data(path)
    require(sha(path) == expected and doc["task"]=="review/package" and doc["token"]==token
            and doc["result"]["verified"]==authority["proof"]==
            sha(local/VERSION/"reports/verification.json"),"Unverified package")
    return dict(build=build, receipt=expected, delivery=verified["delivery"], proof=authority["proof"])


def decision(remaining, protected_alive, reservations, incoming, healthy, sealed,
             closure, unknown, visual_demand):
    if not healthy:
        return "Stale or unhealthy production"
    if protected_alive or reservations or incoming or unknown or visual_demand:
        return "Protected workers, pending demand or ambiguous ownership"
    if remaining or not sealed or not closure:
        return "Protected work or future conditional releases are possible"
    return None


def terminal(root, reason):
    """Stop optional work only. This also notifies the independent Arena watchdog."""
    if not (root/"terminal.json").exists():
        durable(root/"terminal.json", dict(reason=reason, at=time.time()))
    durable(root/"protected-only",data(root/"terminal.json"))


class Transaction:
    """The supervisor serializes calls. No long-running operation owns the capacity lock."""
    def __init__(self, driver):
        self.io = driver
        self.root = driver.root

    def save(self, phase, **payload):
        checkpoint(self.root, phase, **payload)
        self.io.event(phase)

    def transition(self):
        io, root = self.io, self.root
        if (root/"retired.json").exists():
            return io.finish_retired()
        # No write or signal on a protected or unfinished installation.
        io.eligible()
        io.stage_fallback()
        intent=root/"drain.json"
        try:
            if not intent.exists():
                io.eligible()
                with io.guard():
                    io.eligible()
                    initial = io.fence()
                    durable(intent, initial)
            else:
                initial = data(intent)
                io.recover_fence(initial)
            self.save("admission-fenced",inventory=initial)
            io.drain(initial)
            io.eligible()
            proof = io.reconcile(initial)
            self.save("generic-drained",proof=proof)
            if proof["proof"]=="live":
                io.empty(initial)
            else:
                require((root/"terminal.json").exists(),"Unverified retirement missing veto")
            io.commit(initial, proof)
            return io.finish_retired()
        except BaseException:
            # Only a failed, uncommitted attempt can release this parent.
            # From the durable drain onward it must never refill, including on reboot.
            io.abandon()
            raise
