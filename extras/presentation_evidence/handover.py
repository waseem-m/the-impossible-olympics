"""Two-phase handoff. The transaction journal and generic suspension are separate.

Precommit abort leaves the original runtime intact. Once committed, every
recovery boots the same protected-only dispatcher. No automatic HPO resume.
"""
from pathlib import Path
import time
from . import leases
from .safety import Hold, atomic, data, digest, require, sha

PHASES = ("prepared","admission-fenced","generic-drained","recovery-verified",
          "ownership-transferred","protected-only","presentation")
GATES = ("source", "isolation", "recovery", "parity", "capacity", "transition",
         "zero-delay", "rollback", "pilot", "reporting")


def checkpoint(root, phase, **payload):
    require(phase in PHASES or phase in ("aborted","disabled"), "Invalid transition state")
    record = dict(at=time.time(),phase=phase,**payload)
    file = root/"transition.json"
    atomic(root/"journal"/(str(time.time_ns())+"-"+phase+".json"),record)
    atomic(file,record)
    return record


def verify_clearance(document, binding, now):
    """Machine-verifiable evidence is required for every cutover, even after a crash."""
    require(document["compatibility"] == digest(binding), "Changed execution revision")
    require(set(document["checks"]) == set(GATES), "Missing deployment gate")
    for stage, check in document["checks"].items():
        f = Path(check["report"])
        require(sha(f)==check["sha"], "Changed evidence for "+stage)
        result = data(f)
        require(result.get("gate")==stage and result.get("passed") is True and
                result.get("compatibility")==document["compatibility"] and
                result.get("skips")==0 and result.get("checks",0)>0,
                "Unverified "+stage)
        if stage=="zero-delay":
            require(result["protected_wait_increase"]==0 and result["unaccounted"]==0
                    and result["over_limit"]==0 and result["refill_after_fence"]==0,
                    "Timing or allocation regression")
        if stage=="pilot":
            require(result["completed_cohorts"]>=1 and result["generic_starts"]==0
                    and result["actual_simulator"] is True and result["events"]==4
                    and result["both_lengths"] is True, "No genuine end-to-end pilot")
        if stage=="recovery":
            require(result["actual_ppo"] is True and result["age_regressions"]==0
                    and result["families"]==4 and result["exact"] is True, "Recovery not proven")
    require(document["at"]<=now<document["expires"],"Stale cutover checks")


class Transaction:
    """Port methods keep the OS and study-specific actions out of the state machine."""
    def __init__(self, driver):
        self.io = driver
        self.root = leases.directory(driver.workspace)

    def save(self,phase,**payload):
        checkpoint(self.root,phase,**payload)
        self.io.event(phase)

    def rollback(self,reason):
        # Presence of the durable suspension, even if damaged, prevents legacy startup.
        require((self.root/"suspended.json").exists(),"No committed suspension")
        atomic(self.root/"protected-only",dict(reason=reason,at=time.time()))
        self.io.protect()
        self.save("protected-only",reason=reason)

    def transition(self):
        io = self.io
        pending = self.root/"suspended.json"
        if pending.exists():
            self.rollback("Reconciliation after a committed handoff")
            return False
        # No writes (including to the board and private controls) before both guards.
        io.eligible()
        binding = io.compatibility()
        verify_clearance(io.clearance(),binding,time.time())
        io.eligible()
        self.save("prepared",binding=digest(binding))
        try:
            with io.guard():                       # short, nonblocking capacity mutex
                io.eligible()
                initial = io.fence()               # can include live generic children
            self.save("admission-fenced",inventory=initial)
            io.drain(initial)                     # never wait under the mutex
            io.eligible()
            io.reconcile(initial)                 # all exits and queue commits observed
            self.save("generic-drained")
            inventory = io.snapshot()
            io.verify(inventory)
            self.save("recovery-verified",inventory=digest(inventory))
            atomic(self.root/"inventory.json",inventory)
            io.stage_fallback()                   # disabled until suspension is committed
            io.eligible()
            require(io.compatibility()==binding,"Source changed while draining")
            verify_clearance(io.clearance(),binding,time.time())
            io.verify(inventory)
            with io.guard():
                io.eligible()
                io.empty(initial)
                # Point of no return. Both the normal and rollback launch paths
                # are now incapable of creating a generic worker.
                atomic(pending,dict(at=time.time(),inventory=digest(inventory),
                                    implementation=digest(binding),registration=binding["registration"]))
            io.transfer()                         # no subprocess starts while mutex held
            self.save("ownership-transferred")
            io.protect()
            self.save("protected-only")
            io.verify_owner()
            io.verify(inventory)
            io.enable(binding)
            self.save("presentation")
            return True
        except BaseException as exc:
            if pending.exists():
                self.rollback(type(exc).__name__)
            else:
                io.abandon()
                self.save("aborted",reason=type(exc).__name__)
            raise


def decision(remaining, protected_alive, reservations, incoming, healthy, sealed,
             closure, unknown, visual_open):
    """The unchanged parent cannot service requests while parked. Fail closed."""
    if not healthy:
        return "Stale or unhealthy production"
    if protected_alive or reservations or incoming or unknown:
        return "Protected workers, pending demand or ambiguous ownership"
    if remaining or not sealed or not closure:
        return "Protected work or future conditional releases are possible"
    if visual_open:
        return "A new visualization request cannot be ruled out during the handoff"
    return None
