"""Private supplementary computation. This cannot certify a scientific release."""
from . import handover, leases
from .safety import LOCAL, VERSION, data, require, sha

MODE = "retired-residual-v1"


def concurrent(root):
    path = root/"retired.json"
    return path.is_file() and data(path).get("mode") == MODE


def authority(workspace):
    """Bind the complete live verification matrix, independent of package readiness."""
    root = leases.directory(workspace)
    if not concurrent(root):
        return handover.release(workspace)
    require(data(root/"transferred")["retired"] == sha(root/"retired.json")
            and not (root/"protected-only").exists() and not (root/"terminal.json").exists()
            and not (workspace/LOCAL/"hold").exists()
            and (workspace/"rl-distill-hpo-local/capacity/sd-finished").is_file(),
            "Residual authorization withdrawn")
    return dict(handover.delivery(workspace), scope=MODE)


def room(grant):
    """The upstream allocator has already counted children, including revoked ones."""
    if any(grant[k] for k in ("critic_requested","count","visual")):
        return 0
    target, busy = grant["target"], grant["corrected"]
    require(all(type(n) is int and 0<=n<=leases.LIMIT for n in (target,busy)),
            "Bad protected demand")
    return leases.LIMIT - max(target,busy)


def headroom(workspace, jobs):
    """Release ahead of fan-out. This can only reduce the protected allocator's surplus.

    An approaching fit boundary can release a measure alongside its successor fit.
    An unreadable progress snapshot reserves the measurement conservatively.
    Do not compete with seals, bulk confirmation launches or unknown phases.
    """
    extra = 0
    for row in jobs:
        kind = row["kind"]
        if kind == "fit":
            try:
                prefix,career,seed,end = row["id"].split("/")
                if prefix!="fit" or not seed.isdigit() or career in ("",".",".."):
                    return leases.LIMIT
                path = workspace/LOCAL/VERSION/"common/training"/career/seed/"progress.json"
                left = int(end)-int(data(path)["age"])
                # One full ~209k progress interval plus over 20s to yield on a fast CPU.
                extra += int(left <= 327680)
            except (KeyError, OSError, TypeError, ValueError):
                extra += 1
        elif kind not in ("measure", "report", "confirm"):
            return leases.LIMIT
    return extra
