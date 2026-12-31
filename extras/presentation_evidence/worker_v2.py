"""Residual worker. Invocation requires an active process-bound lease."""
from pathlib import Path
import os
import sys
import time

if __name__ == "__main__" and not __package__:
    # An absolute script invocation otherwise shadows the simulator's core/arena.py.
    if sys.path and Path(sys.path[0]).resolve()==Path(__file__).resolve().parent:
        sys.path.pop(0)
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    __package__ = "presentation_evidence"

from . import leases, scoring
from .safety import Hold, data, require


def recover_abandoned(workspace, lease):
    # Only private interrupted batches. Never reclaim an unverified old owner.
    for token in leases.stale_tokens(workspace):
        require(leases.TOKEN.fullmatch(token), "Bad owner")
        old = data(lease.root/"owners"/(token+".json"))
        if leases.live(old["worker"]):
            continue
        state = data(lease.root/"leases.json")
        if old["lease"] not in state["leases"]:
            scoring.recover(workspace, lease, token)


def run(workspace, token):
    end = time.monotonic()+5
    while True:
        try:
            lease = leases.Lease(workspace, token)
            break
        except (Hold, FileNotFoundError):
            if time.monotonic() >= end:
                return 75
            time.sleep(.05)
    require(lease.registration == scoring.REGISTRATION, "Foreign panel")
    heartbeat = lease.root/"beats"/token
    while True:
        heartbeat.touch()
        recover_abandoned(workspace, lease)
        if not scoring.run_one(workspace, lease) or lease.stage == "trial":
            return 0


if __name__ == "__main__":
    require(len(sys.argv)==3 and sys.argv[-1]=="hpo.score", "Missing counted worker marker")
    os.umask(0o077)
    try:
        sys.exit(run(Path(__file__).resolve().parents[3], sys.argv[1]))
    except Hold as exc:
        print("Scoring held", exc, flush=True)
        sys.exit(75)
    except Exception as exc:
        from .endpoint_ledger import contention
        if contention(exc):
            sys.exit(75)
        raise
