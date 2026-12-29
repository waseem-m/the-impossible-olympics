"""One accounted, non-scoring job. A successful rehearsal only unlocks the trial."""
from pathlib import Path
import os
import shutil
import sys
import time

if __name__=="__main__" and not __package__:
    # An absolute script invocation otherwise shadows the simulator's core/arena.py.
    if sys.path and Path(sys.path[0]).resolve()==Path(__file__).resolve().parent:
        sys.path.pop(0)
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    __package__="presentation_evidence"

from . import arena, dispatch, handover, leases, recovery, scoring, residual
from .freeze import scoring_stop
from .safety import LOCAL, Hold, data, digest, require, sha

REQUIRED = {
    "test_live_permissions_before_package", "test_spare_slots_pre_yield_and_pressure",
    "test_adoption_uses_actual_retirement_receipts",
    "test_residual_trial_while_six_protected","test_unverified_generations_cannot_transfer",
    "test_early_panel_only_counts_before_release", "test_early_panel_rechecks_before_freeze",
    "test_endpoint_panel_busy_repeated_then_recover",
    "test_endpoint_wrapped_lock_codes_and_resume","test_endpoint_noncontention_stays_hard",
    "test_endpoint_registration_survives_verified_rebind",
    "test_endpoint_repeated_transient_holds_resume_exactly_once",
    "test_endpoint_transient_callback_preserves_hard_budget",
    "test_interval_bound_tampering","test_interval_suppression_and_shared_draws",
    "test_joint_outcome_redistribution","test_endpoint_evidence_snapshot_survives_recovery",
    "test_endpoint_drain_restoration_and_restart","test_endpoint_arena_preemption_and_rollback",
    "test_endpoint_rollback_overrides_successful_restore","test_endpoint_refresh_and_evidence_readback",
    "test_endpoint_early_restore_and_freeze_veto","test_endpoint_dashboard_never_waits_on_leases",
    "test_endpoint_failed_verifier_not_authorized","test_endpoint_report_commit_readback",
    "test_endpoint_archive_integrity","test_endpoint_archive_rejects_swaps_and_wrong_ages",
    "test_endpoint_judge_scope_and_native_clock","test_endpoint_physical_and_adjudication_checks",
    "test_trial_scope_and_group_barriers","test_full_batch_grid_without_simulation",
    "test_live_owner_blocks_recovery_and_prefix_survives","test_proof_interruption_resumes_without_repetition",
    "test_recovery_rejects_tampered_registration_or_receipt","test_stale_owner_cannot_publish",
    "test_bounded_hard_errors_require_release","test_registration_rejects_missing_queue_and_wrong_trial",
    "test_interrupted_prefix_cannot_change_identity","test_support_and_compounding",
    "test_matched_resampling_and_scenario_rejection","test_archived_support_counts","test_private_report_readback",
    "test_watchdog_retains_flock_on_lookup_failure","test_watchdog_requires_pinned_owner",
    "test_revocation_during_archive_hash_and_manifest_commit","test_archive_proof_requires_current_permission",
    "test_archive_permit_revocation","test_archive_stops_on_release_change",
    "test_failed_pilot_cannot_authorize_after_cooldown","test_exit_binding_and_lost_reap",
    "test_counted_pilot_trial_and_full_progression","test_exact_script_import_precedence","test_release_denies_stale_revoked_and_wrong_package",
    "test_restricted_authorization_sequence","test_natural_reboot_no_generic_entry",
    "test_identical_rewrites","test_disposable_shared_filesystem",
    "test_same_inode_and_contents_after_two_renames","test_nonempty_member_metadata_and_exit_failures",
    "test_read_only_inventory_and_identical_retries","test_only_exact_historical_log_gap_allowed",
    "test_disposable_ledger_isolation","test_mandatory_corruption_and_alias",
    "test_verified_before_freeze_then_separate_updates","test_order_and_unique_claims_without_generic",
    "test_no_protected_side_effects","test_nonempty_linux_transition","test_late_retirement",
    "test_budget_and_storage_boundaries","test_restricted_scope_required_on_partial_recovery_and_commit",
    "test_real_first_receipt_restart_then_scale","test_corrupt_trial_cannot_scale",
    "test_yield_resume_exact_prefix_no_double_scoring","test_stale_identity_and_bad_owner",
    "test_private_pilot_excludes_registered_keys_and_withdrawal",
    "test_scientific_parity_with_v1_on_synthetic_engine","test_real_sealed_binding_if_present",
}


def verified_tests(workspace,root):
    tested=data(root/"tested.json")
    ids=tested["tests"]
    require(tested["registration"]==scoring.REGISTRATION and tested["drivers"]==dispatch.revisions(workspace)
            and tested["success"] and not tested["skips"] and tested["count"]==len(ids)==len(set(ids))
            and REQUIRED <= {s.split(".")[-1] for s in ids}, "Missing or stale operational verification")
    return digest(tested)


def validate_pilot(result,binding):
    require(result["gate"]=="pilot" and result["compatibility"]==digest(binding)
            and result["passed"] is True and result["completed_cohorts"]==result["events"]==4
            and result["generic_starts"]==result["skips"]==0 and result["actual_simulator"] is True
            and result["both_lengths"] is True and result["checks"]==120
            and len(result["roster"])==len(result["namespace"])==64,"Incomplete simulator rehearsal")


def inventory(workspace, root, retired, *, permit):
    from . import retirement_audit
    folder=root/"archive"
    done=root/"archive-verified.json"
    require(permit(), "Retirement audit unavailable")
    result=data(done) if done.exists() else retirement_audit.audit(workspace,folder,permit=permit)
    q=retired["persistence"]
    require(q["proof"] in ("static","live") and result["queue_sha"]==q["queue_sha"]==
            sha(workspace/recovery.BASE/"queue.json")==sha(folder/"queue.json")
            and result["registration_sha"]==q["registration_sha"]==sha(folder/"registration.json")
            and result["log_sha"]==retired["log_sha"]==sha(workspace/recovery.LOG)==sha(folder/"worker-time.jsonl")
            and result["manifest_sha"]==sha(folder/"manifest.json"),"Unreconciled retirement inventory")
    require(permit(), "Retirement proof revoked")
    if not done.exists():
        retirement_audit.commit_proof(done,result,permit=permit)
    return digest(result)


def permit(workspace, root, key):
    # This capability is distinct from the scoring leases and cannot claim a batch.
    slot=data(root/"verifier.json")
    grant=data(workspace/LOCAL/"grant.json")
    now=time.time()
    require(slot["token"]==key and slot["worker"]==leases.identity(os.getpid())
            and leases.live(slot["owner"]) and slot["owner"][0]==grant["pid"]
            and slot["epoch"]==grant["epoch"] and 0<=now-slot["at"]<leases.TTL
            and grant["supplementary"]==1 and residual.room(grant)>=1
            and (not (grant["corrected"] or grant["target"]) or
                 (residual.concurrent(root) and grant["target"]==grant["corrected"]))
            and not (workspace/LOCAL/"hold").exists() and arena.held(workspace)
            and not (root/"protected-only").exists() and not (root/"terminal.json").exists(),
            "Verification lease unavailable")
    shared=Path("/mnt/shared")
    require(shared.is_mount(),"Mount unavailable")
    leases.bounds(grant,data(workspace/LOCAL/"status.json"),now,scoring_stop(root.parent),
                  min(grant["usage"]["shared"],shutil.disk_usage(shared).free),
                  min(grant["usage"]["local"],shutil.disk_usage(workspace).free))
    return True


def perform(workspace, key):
    from . import simulation_fixture
    root=leases.directory(workspace)
    start=time.monotonic()
    while True:
        try:
            permit(workspace,root,key)
            break
        except (FileNotFoundError,Hold):
            if time.monotonic()-start>8:
                return 75
            time.sleep(.1)
    tested=verified_tests(workspace,root)
    authority=residual.authority(workspace)
    retired=data(root/"retired.json")

    def archive_permit():
        require(authority==residual.authority(workspace) and (residual.concurrent(root) or dispatch.closed(workspace)==(0,True,True))
                and tested==verified_tests(workspace,root) and retired==data(root/"retired.json")
                and (root/"transferred").is_file(), "Retirement authorization changed")
        return permit(workspace,root,key)

    archive=inventory(workspace,root,retired,permit=archive_permit)
    permit(workspace,root,key)
    binding=dispatch.compatible(workspace)
    # Both admission and the proof lease are rechecked during simulation.
    result=simulation_fixture.prove(workspace,permit=lambda:permit(workspace,root,key),
                                    compatibility=binding)
    validate_pilot(result,binding)
    require(tested==verified_tests(workspace,root) and binding==dispatch.compatible(workspace)
            and authority==residual.authority(workspace) and permit(workspace,root,key),
            "Verification changed during rehearsal")
    handover.durable(attempt(root,key)/"proposal.json",dict(binding=binding,tests=tested,release=authority,
        inventory=archive,retirement=digest(retired),pilot=result,at=time.time(),
        expires=scoring_stop(root.parent),token=key))
    return 0


def attempt(root,key):
    require(leases.TOKEN.fullmatch(key), "Invalid verifier token")
    return root/"attempts"/key


def record_exit(root, child, pool, rc):
    """Only the parent that reaped this process may certify its proposal."""
    proc,key,worker,started=child
    folder=attempt(root,key)
    proposal=folder/"proposal.json"
    slot=data(root/"verifier.json")
    finished=time.time()
    expected=dict(token=key,owner=pool.owner,epoch=pool.epoch,worker=worker)
    require(not (folder/"exit.json").exists(), "Duplicate verifier exit")
    accepted=None
    if (type(rc) is int and rc==0 and worker and proc.pid==worker[0]
            and all(slot[k]==v for k,v in expected.items()) and not leases.live(worker)
            and pool.owner==leases.identity(os.getpid()) and started<=slot["at"]<=finished
            and proposal.is_file()):
        c=data(proposal)
        if c.get("token")==key and started<=c.get("at",0)<=finished:
            accepted=digest(c)
    handover.durable(folder/"exit.json",dict(expected,started=started,finished=finished,
                                             returncode=rc,proposal=accepted))
    return bool(accepted)


def successful(root):
    # A dead child, unpaired proposal or previous attempt is never evidence of success.
    path=root/"verifier.json"
    return path.exists() and _accepted(root,data(path))


def _accepted(root,slot):
    folder=attempt(root,slot["token"])
    if not (folder/"exit.json").is_file():
        return False
    receipt=data(folder/"exit.json")
    if type(receipt["returncode"]) is not int or receipt["returncode"]!=0 or not receipt["proposal"]:
        return False
    require(all(receipt[k]==slot[k] for k in ("owner","worker","epoch","token"))
            and not leases.live(slot["worker"]) and receipt["started"]<=slot["at"]<=receipt["finished"]
            and sha(folder/"proposal.json")==receipt["proposal"], "Unverified verifier exit")
    return True


def _verified_proposal(workspace,root):
    slot=data(root/"verifier.json")
    require(_accepted(root,slot), "Missing successful verifier exit")
    key=slot["token"]
    folder=attempt(root,key)
    c=data(folder/"proposal.json")
    require(c["token"]==key and digest(c)==data(folder/"exit.json")["proposal"]
            and c["at"]<=time.time()<min(c["expires"],scoring_stop(root.parent))
            and c["release"]==residual.authority(workspace) and c["tests"]==verified_tests(workspace,root)
            and c["inventory"]==sha(root/"archive-verified.json") and c["retirement"]==sha(root/"retired.json")
            and c["binding"]["registration"]==scoring.REGISTRATION,"Stale qualification")
    validate_pilot(c["pilot"],c["binding"])
    return c


def clearance(workspace,root):
    c=_verified_proposal(workspace,root)
    require(sha(root/"clearance.json")==digest(c),"Changed clearance")
    return c["binding"]


def retry(root,reason,now):
    path=root/"retry.json"
    n=1+(data(path)["attempts"] if path.exists() else 0)
    handover.durable(path,dict(attempts=n,reason=reason,after=now+min(300,30*2**min(n-1,4))))
    if n>=4:
        handover.terminal(root,reason)


def authorize(workspace,root):
    """Read back the proof after the child has exited. No generic restart on failure."""
    proposal=_verified_proposal(workspace,root)
    approved=root/"approved.json"
    if not approved.exists():
        handover.durable(root/"clearance.json",proposal)
    binding=proposal["binding"]
    require(sha(root/"clearance.json")==digest(proposal),"Changed clearance")
    if approved.exists():
        require(data(approved)==binding,"Changing trial binding")
    else:
        handover.durable(approved,binding)
        handover.checkpoint(root,"trial-authorized",approval=digest(binding),proof=sha(root/"clearance.json"))


if __name__=="__main__":
    require(len(sys.argv)==3 and sys.argv[-1]=="hpo.score" and leases.TOKEN.fullmatch(sys.argv[1]),
            "Missing counted verification slot")
    os.umask(0o077)
    try:
        sys.exit(perform(Path(__file__).resolve().parents[3],sys.argv[1]))
    except Hold as exc:
        print("Verification held",exc,flush=True)
        sys.exit(75)
    except Exception as exc:
        from .endpoint_ledger import contention
        if contention(exc):
            sys.exit(75)
        raise
