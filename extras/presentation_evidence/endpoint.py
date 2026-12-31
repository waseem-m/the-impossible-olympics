"""Register a private retrospective experiment. This command never grants a worker."""
from contextlib import closing
from pathlib import Path
import os
import re
import time

from . import arena, dispatch, first_batch, freeze, handover, leases, qualification, scoring
from .safety import LOCAL, data, digest, readonly, require, science, sha

VERSION = "final-endpoint-diagnostic-v1"
LIMIT = 8
PANEL = "panel-drained.json"
ENTRY = "endpoint-enrolled.json"
AGES = 12_582_912
SEEDS = (209101, 209102, 209103)
CONFIGS = ("Fast-B-speed0.1", "Fast-C-speed0.1", "Living2-B-speed0.1", "Living2-C-speed0.1",
           "Mix2-B-speed0.1", "Mix2-C-speed0.1", "Fast-B-speed0.25", "Fast-B-speed0.5")
GROUPS = [[f"{c}-gae0.995-kl0-{s}-{AGES}" for c in CONFIGS[j:j+2] for s in SEEDS]
          for j in range(0, 8, 2)]
# Existing C rows. Two legal finishes (including a late 48 m finish) and a fall.
SMOKE = [[24, 1744101000], [48, 1744101000], [24, 1744101128]]

# Only these operational/verification sources may change across this update.
# The registered clocks, scenario builder, judges and prior panel stay pinned.
REVIEW_FILES = {
    "activation.py", "boot_v2.py", "worker_v2.py", "dispatch.py", "display.py", "freeze.py", "handover.py", "leases.py",
    "residual.py", "test_dispatch.py", "test_residual.py", "test_early_display.py",
    "endpoint.py", "endpoint_control.py", "endpoint_ledger.py", "endpoint_report.py",
    "endpoint_stats.py", "endpoint_worker.py", "qualification.py",
    "test_endpoint_handoff.py", "test_endpoint_intervals.py", "test_endpoint_ledger.py",
    "test_endpoint_safety.py", "test_endpoint_stats.py",
}


def directory(workspace):
    path = leases.directory(workspace).parent / VERSION
    require(path.absolute() == path.resolve() and all(not (path / child).is_symlink() for child in
            ("authorization", "reports", "registration.json", "registration.sha256", "work.sqlite",
             "receipts", "leases.json", "beats")), "Unsafe diagnostic storage")
    return path


def register(workspace):
    from . import endpoint_data, endpoint_ledger
    root = leases.directory(workspace)
    out = directory(workspace)
    require(not any((root / n).exists() for n in ("retired.json", "drain.json", "transferred",
            "terminal.json", "protected-only", PANEL)) and arena.held(workspace), "Already transitioning")
    tests = qualification.verified_tests(workspace, root)
    spec = endpoint_data.build(workspace)
    require(spec["version"] == VERSION and set(spec["participants"]) == set(sum(GROUPS, []))
            and all(len(spec["scenarios"][s]) == 176 for s in ("24","48")), "Incomplete inputs")
    spec.update(groups=GROUPS, smoke=SMOKE, tests=tests, panel=scoring.REGISTRATION,
                analysis=dict(label="Supplementary matched evaluation", split="original validation",
                              contrasts=["B-A","C-B","C-A"], paired_min_per_seed=20,
                              common_min_per_seed=20, bootstrap="matched scenario keys", seed=648,
                              replications=2000, interval=.975, seed_weighting="equal",
                              completion_margin=.05, speed_margin=.03, selection=False),
                resources=dict(batch=16, races=8448, batches=528, workers=LIMIT,
                               reserve_visual=leases.MAX_VISUAL, scoring_stop=arena.RETURN_BY))
    endpoint_ledger.initialize(out, spec)
    for name in ("authorization","reports","beats"):
        (out / name).mkdir(mode=0o700,exist_ok=True)
    entry = dict(registration=digest(spec), tests=tests, panel=scoring.REGISTRATION,
                 science=list(science(workspace)), version=VERSION)
    require(sha(out/"registration.json")==entry["registration"] and
            qualification.verified_tests(workspace,root)==tests and not (root/"drain.json").exists(),
            "Installation changed during registration")
    path = root / ENTRY
    if not path.exists():
        handover.durable(path,entry)
    require(data(path)==entry,"A different registration is already installed")
    return entry


def binding_record(root,entry,current):
    """Require both preserved test receipts and an exact enrollment-specific link."""
    before=entry["tests"]
    def archived(key):
        require(re.fullmatch("[0-9a-f]{64}",key),"Unsafe binding key")
        path=root/"bindings"/key/"tested.json"
        record=data(path)
        require(not path.is_symlink() and sha(path)==key==digest(record)
                and record["success"] and not record["skips"]
                and record["registration"]==entry["panel"]==scoring.REGISTRATION
                and record["count"]==len(record["tests"])==len(set(record["tests"])),
                "Changed deployment receipt")
        return record
    a,b=archived(before),archived(current)
    old,new=a["drivers"]["local"],b["drivers"]["local"]
    changed={p for p in set(old)|set(new) if old.get(p)!=new.get(p)}
    require(a["drivers"]["upstream"]==b["drivers"]["upstream"]
            and set(a["tests"])<=set(b["tests"]) and set(old)<=set(new)
            and changed<=REVIEW_FILES,"Unreviewed source change or lost regression coverage")
    return dict(enrollment=digest(entry),registration=entry["registration"],
                original=before,active=current,changed=sorted(changed))


def spec_for(workspace):
    root = leases.directory(workspace)
    out = directory(workspace)
    entry = data(root/ENTRY)
    spec = data(out/"registration.json")
    require(entry["registration"] == digest(spec) == sha(out/"registration.json") ==
            (out/"registration.sha256").read_text().strip()
            and spec["version"] == entry["version"] == VERSION
            and spec["panel"] == entry["panel"] == scoring.REGISTRATION
            and spec["tests"] == entry["tests"]
            and spec["groups"] == GROUPS and spec["smoke"] == SMOKE
            and spec["semantics"] == data(workspace/LOCAL/"r41/active.json")["semantics"],
            "Diagnostic registration changed")
    current=qualification.verified_tests(workspace,root)
    if current!=entry["tests"]:
        record=binding_record(root,entry,current)
        link=root/"bindings"/current/"endpoint-binding.json"
        require(link.is_file() and not link.is_symlink() and sha(link)==digest(record),
                "Missing or stale diagnostic compatibility proof")
    return spec


def before_stop(base,now):
    return now < min(arena.RETURN_BY,freeze.scoring_stop(base))


def window(base,now):
    """Yield to every presentation freeze, even when the next slide set is late."""
    reserve = freeze.reserve(base)
    return before_stop(base,now) and all(not cut.timestamp()-reserve <= now < cut.timestamp()+60
                                         for cut in freeze.CUTS)


def veto(workspace,now):
    root=leases.directory(workspace)
    out=directory(workspace)
    require(not any((root/n).exists() for n in ("terminal.json","protected-only"))
            and not any((out/n).exists() for n in ("withdrawn","protected-only"))
            and not (workspace/LOCAL/"hold").exists() and window(root.parent,now)
            and (workspace/"rl-distill-hpo-local/capacity/sd-finished").is_file(),
            "Rollback, withdrawal, protected work or time reserve")


def inventory(base):
    """Hash a closed read transaction. This is not the independent receipt review."""
    require(sha(base/"registration.json")==scoring.REGISTRATION, "Panel registration changed")
    with closing(readonly(base/"work.sqlite")) as db:
        rows=db.execute("SELECT id, seal, status, token, packet, finished FROM batches ORDER BY id").fetchall()
    require(len(rows)==2268 and len({r[3] for r in rows})==2268 and
            all(s==scoring.REGISTRATION and state=="done" and token and packet and len(packet)==64
                and at and at>0 for _,s,state,token,packet,at in rows),"Unfinished panel")
    return digest(rows)


def drain(workspace,pool):
    """Commit before announcing 'Panel complete'. Do not wait here for rendering."""
    root=leases.directory(workspace)
    require(not pool.children and pool.stage=="full" and not data(root/"leases.json")["leases"]
            and first_batch.stage(workspace,root)=="full", "Unreconciled panel leases")
    grant=data(workspace/LOCAL/"grant.json")
    require(grant["epoch"]==pool.epoch and grant["pid"]==pool.owner[0] and
            not any(grant[k] for k in ("supplementary","generic","visual","corrected","critic_requested")),
            "Awaiting zero occupancy")
    report=dict(packets=inventory(root.parent/"supplement"),registration=scoring.REGISTRATION,
                first=sha(root/"first-verified.json"),approval=sha(root/"approved.json"),
                release=handover.release(workspace), owner=pool.owner, epoch=pool.epoch,
                permission=dispatch.permitted(workspace,root,time.time()), at=time.time())
    require(arena.held(workspace) and not (root/PANEL).exists(),"Unexpected handoff")
    handover.durable(root/PANEL,report)


def restored(workspace,drained):
    """A restored inode alone may indicate a manual override or deadline rollback."""
    root,pop=arena.folders(workspace)
    hold=data(root/"arena-hold.json")
    receipt=data(root/"arena-restored.json")
    require(receipt["reason"]=="Scoring drained" and
            hold["at"] <= drained["at"] <= receipt["at"] <= time.time()
            and before_stop(root.parent,receipt["at"])
            and not (pop/arena.HELD).exists() and
            arena.stamp(pop/"enabled")==hold["stamp"]==receipt["stamp"],
            "Missing normal Arena restoration")
    return digest(receipt)


def _binding(workspace,root):
    # The earlier authorization was issued while Arena was held. Verify the
    # same scientific inputs after restoration, without re-issuing that permit.
    raw=data(workspace/LOCAL/"r41/active.json")
    accepted=data(root/"approved.json")
    require(accepted==qualification.clearance(workspace,root)
            and accepted["drivers"]==dispatch.revisions(workspace)
            and accepted["registration"]==scoring.REGISTRATION
            and accepted["launcher"]==sha(Path(raw["path"])/"run")
            and accepted["workers"]==leases.LIMIT,"Invalid panel clearance")
    return accepted["permission"]


def basis(workspace, *, full=False):
    """Independently recompute prerequisites, including any subsequent withdrawal."""
    root=leases.directory(workspace)
    veto(workspace,time.time())
    doc=data(root/PANEL)
    entry=data(root/ENTRY)
    require(doc["registration"]==entry["panel"]==scoring.REGISTRATION and
            doc["approval"]==sha(root/"approved.json") and doc["first"]==sha(root/"first-verified.json")
            and doc["release"]==handover.release(workspace) and
            doc["permission"]==entry["science"]==list(science(workspace,full=full))
            and doc["permission"]==_binding(workspace,root)
            and data(root/"transferred")["retired"]==sha(root/"retired.json")
            and dispatch.closed(workspace)==(0,True,True) and dispatch.remaining(workspace)==0,
            "Closed panel evidence or authority changed")
    if full:
        require(inventory(root.parent/"supplement")==doc["packets"]
                and first_batch.stage(workspace,root)=="full", "Panel inventory changed")
    return dict(drain=digest(doc), restoration=restored(workspace,doc),
                enrollment=digest(entry), registration=entry["registration"],permission=doc["permission"])


if __name__=="__main__":
    os.umask(0o077)
    print(register(Path(__file__).resolve().parents[3]))
