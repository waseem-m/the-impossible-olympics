# The Impossible Olympics · Classroom evidence

Open `rl-presentation-local/index.html` in the workspace. It is an offline snapshot. Reload the file to see the latest refresh. It contains no web requests or campaign controls.

* **Story** starts with historical running, geometry and sensor evidence. A verified eligible parent gain or championship finding can move a comparison forward. Distinctive techniques also have a place here. A slide's position has no statistical meaning.
* **Confirmed** contains complete corrected comparisons. Every cohort keeps its registered split, distance and support. A displayed frontier refers only to the field in that plot. Finisher-only pace can be misleading. Read completion, joint counts and paired speed together. Below 20 joint finishes the paired speed is withheld.
* **Learning curves** separates development and validation. A point requires all paired seeds at the same checkpoint with both splits, both distances and every tier for Final and the three critic studies. The lines show individual training seeds. Scenario counts do not increase the number of training seeds.
* **Backup** includes limitations, negative or inconclusive comparisons and the clock and termination example. **Pending** makes incomplete coverage explicit. Incomplete blocks carry no conclusions.
* **Supplement** is a separate descriptive study. Each title identifies its cohort, protocol and evidence version. Every table carries the label “Supplementary matched evaluation.” Its outcomes cannot influence training, eligibility, selection or official release.

The dashboard uses released historical summaries, sealed receipts and completed corrected outputs. Historical fixed-duration results and corrected fixed-distance results stay separate. The sensor demonstration concerns first-bar clearance only. Protected test banks are never opened. Excluded curriculum records can remain required scientific controls without becoming presentation material.

## Operation

Use the presentation execution worktree, at the same workspace level as the private archives, correction outputs and fixed-distance checkout. Run these commands from its `extras` directory with Python 3.11+ and the system time zone database.

```bash
/usr/bin/python3 -B -m unittest discover -s presentation_evidence -t .
/usr/bin/python3 -B -m presentation_evidence prepare
/usr/bin/python3 -B -m presentation_evidence refresh
bash presentation_evidence/install.sh install
/usr/bin/python3 -B -m presentation_evidence status
systemctl --user list-timers olympics-presentation-evidence.timer
```

Preparation rechecks the roster against local private archives and refuses to replace a different registration. Tests using private manifests skip on a standalone clone. For the disposable release tests, set `CORRECTION_SRC` to the directory containing the reviewed correction package's `presentation.py` if that sibling checkout is elsewhere. Those tests exercise the original ledger, receipt joins and release checks on synthetic evidence with expensive numerical workers and rendering replaced by fixtures.

The separate user timer refreshes metadata every ten minutes at idle CPU and I/O priority with a 5% single-core ceiling. It claims no campaign workers. `status.json` identifies the last successful update and HTML checksum. `summary.json` contains the tables and provenance. Each freeze needs a successful new refresh, verified HTML readback and a matching receipt **before** the cut. Israel time applies throughout.

| Cut | Deliverable |
|---|---|
| Dec 29, 18:00 | First readiness check |
| Dec 30, 06:00 | Contingency check |
| Dec 30, 18:00 | Classroom snapshot |
| Dec 31, 08:30 | Last research snapshot |

By default private scoring closes by 17:30 on Dec 30 and the final classroom refresh window begins at 17:45. Three attempts are available. Measured refresh time can extend the reserve. Missing or corrupt snapshots carry a warning. A late page cannot replace a missed cut. Later evidence goes under `research/`. The reporting-only override has its own rollback, `bash presentation_evidence/install.sh rollback`, which checks the installed files and retains the v1 base units. Do not revert to an old reporting timer across an already frozen snapshot.

## Admission boundary

The companion reads official results through read-only SQL. Optional jobs have no official registration, permission, receipt or retry. The dispatcher continues using the upstream protected allocator for its normal duties. The native ledger binds task identity to registration and prerequisites. Early copies could invalidate a future registration. Normal collection and selection remain authoritative, including full self-distillation dependencies, legacy structures, conditional branches and Final Robustness → Critic I → II → III. Each of those four studies requires all three 176-scenario blocks at each distance and publisher checks. Independent sections require a current G1–G7 binding before and after extraction. Internal snapshots confer no publication authority. Official release still requires G1–G10 and final evidence verification.

The supplementary registration freezes 81 deployment views of 77 weight files by digest, including the original exhibition, all 24 original Cat endpoints, later 20-second policies, Stride's two views, Tempo, Glide, historical specialists and matched cohorts. The roster includes per-deployment source evidence, aliases, seed roles, native clocks and omissions. Representative views are separate from paired method cohorts. A 256-command Cat stays at its trained clock floor after command 256. The same 224 fresh keys per distance cover 32 nominal, 128 ordinary and 64 hard scenarios. The extended draw uses an additional offset. Both sets are outside the legacy 32-bit domain, and registration also checks explicit confirmation keys. No protected data is needed for that check.

The full supplementary design is 36,288 races in 2,268 batches of 16. The estimate of 4.02 worker-hours at historical mean rates and 6.57 at slow observed rates excludes scheduling waits. These are conditional costs, without an ETA guarantee. The original dispatcher cannot issue a verified revocable residual lease to this companion. The retirement timer observes mandatory closure. Only the replacement dispatcher can launch the isolated rehearsal and registered workers. Do not insert optional tasks in the official ledger. Absent, pending, running, interrupted, failed, deferred, completed and corrupt optional storage are tested independently of mandatory verification.

Any future scoring requires a dispatcher-owned lease within the combined 21 slots, intact permissions, pinned simulator, current registration and timely mandatory completion. The resource veto additionally protects more than 25 GiB shared and 21 GiB Linux plus bursts and concurrent use. Preserve original Critic III, visualization, mandatory corrected work and conditional branches ahead of optional scoring. Generic HPO retains its existing evidence but no future admissions. A stale lease, revoked permission, failed verification or projected delay must defer the optional work. Completion of a private batch cannot satisfy an official dependency.

## Temporary Arena hold

The Arena has a shared authorization file. An expired timestamp could start the post-campaign consumer. Instead, hold the original inode under a private name. The hold prevents new custom race requests and automatic simulation starts. Imports, playback, dashboards, publication and request records continue to work. Authorized workers finish the race already in progress and leave at a normal grant boundary. No job record or attempt is edited.

From the execution checkout's `extras` directory, verify the independent user timer before applying the hold.

```bash
bash presentation_evidence/arena_restore.sh
/usr/bin/python3 -B -m presentation_evidence.arena status
/usr/bin/python3 -B -m presentation_evidence.arena hold
/usr/bin/python3 -B -m presentation_evidence.activation probe
```

The timer runs a private, standard-library-only copy of the restore helper. It checks every minute for a drained panel, rollback or the scoring cutoff. The fixed backstop is Dec 30 at 17:30 Israel time, including if scoring never starts. The next timer tick after login also checks an overdue hold. It restores the exact window, ownership and permissions. It refuses a conflicting change. For early recovery use `python3 -B -m presentation_evidence.arena restore`. Reopening the Arena vetoes optional admissions. Verify the actual grant and player after any change. Keep the user manager and private directory available.

## Permanent retirement and protected takeover

Exploratory generic HPO is cancelled. Its scheduler remains the shared capacity owner until protected release. The original owner may still fill gaps before that point. Never restart it during mandatory work. HPO-derived corrections, the Final → I → II → III graph and the parked follow-up agenda remain independent of retirement.

The following commands are for the designated Linux host, from the execution checkout's `extras` directory. They require the existing sealed roster, a verified Arena hold and the reviewed upstream checkouts. Run the preflight once per implementation revision. It runs the complete disposable suite, including a temporary directory on shared NTFS. Missing private fixtures prevent installation.

```bash
nice -n 19 ionice -c 3 /usr/bin/python3 -B -m presentation_evidence.preflight
bash presentation_evidence/retire.sh
systemctl --user status olympics-generic-retirement.timer
/usr/bin/python3 -B -m presentation_evidence.activation probe
```

The timer observes the official ledger every 30 seconds. Until the official package, G1–G10 authorization, parked agenda or actual closure and physical release are verified, it has no worker or allocation authority. A natural shutdown after the global window can retire without certifying completion. Only the monitor can install the permanent no-generic entry. It leaves the original queue, checkpoints, optimizer states, requests and receipts in place as historical evidence. No launch, generation, confirmation, retry or resume path remains in the replacement owner.

1. The private journal is in `rl-presentation-local/execution-v2/`. Read `monitor.json` for the latest admission check. A quiet tick alone is insufficient. After release, fence the known legacy parent during its post-save sleep, verify physical children and request checkpoint yields. Scores may finish. The capacity mutex is released during the drain.
2. Reconcile the actual child identities and log suffix with the collector waiting on the admission lock. Require two completed atomic replacements via directory notifications and validate the queue and registration contents. Inode reuse and identical bytes are normal. Missing or ambiguous proof vetoes supplementary scoring. An inactive source uses independent, stable readback and an exclusive runner lock. It never asserts a live write occurred.
3. The durable `retired.json` records final evidence. Only the empty legacy owner may be replaced. The replacement services protected demand through the existing allocator. The `transferred` receipt ends monitoring. No post-retirement rollback reopens generic HPO. The watchdog holds the inherited admission lock across service lookup failures and retries until it verifies a stop or the pinned process exits.
4. One accounted verifier checks the archive and runs 120 disjoint simulator races. During the scan, the verifier rechecks release authority, its lease, resource limits, rollback and deadlines at one-second intervals while processing data and immediately before publishing proofs. Keep `archive/manifest.json` and the historical cleanup receipts. Eight historical score receipts lacking a collector entry are bound by their exact request and result hashes. Any new discrepancy withholds scoring. No training is needed to verify the archive.
5. Each verifier writes a private proposal. Only the dispatcher can attest a successful child exit for that exact token, process generation, dispatch epoch and proposal hash. Failed or unobserved exits retain their evidence but cannot authorize scoring. With the matching exit receipt, `clearance.json` and the tested sources allow a single registered 16-race trial. The trial is admissible only for the recorded athlete, checkpoint and scenarios. `first-verified.json` requires actual receipt readback, correct adjudication, owner exit and lease reconciliation. A valid pilot race never substitutes for a registered result. A committed trial is counted once and recovered without repetition.
6. The private leases expire in 15 seconds without renewal. Process generation, boot, source, current science authority, storage and the 21-worker ceiling constrain every batch. Progress is recoverable by race. Existing workers retain physical slots until exit. Reports remain isolated from mandatory release.

The observer and Arena restoration have separate deadlines. A temporary verification retry keeps the hold and has no scoring authority. A terminal failure, exhausted retries or the reporting reserve closes scoring and restores Arena through its independent timer. After retirement the command `python3 -B -m presentation_evidence.activation rollback` invokes that protected-only path. Keep the tested override, retirement records and service entry in place. Inspect the private worker log and transition journal for a failure. Never create a permission file manually.

## Scoring order and costs

Finish the representative Cat running, Cat hurdles, Biped hurdles and Biped running cohorts in order, followed by the 24 original Cat endpoints, then the remaining matched groups. The barrier includes in-flight races. Reuse shared actors exactly once within the sealed design. The v2 executor preserves v1 batch IDs, scoring and evidence checksums. Numerical support, joint finishers and matched pace accompany verified comparisons. Partial results stay pending. Supplementary completion has no bearing on official release or championship claims.

Budget estimates exclude the CPU cost of verifying receipts and loading models. The dispatcher estimates remaining elapsed time from actual completed batches at stable concurrency. If the verified transition never becomes possible, no supplementary evidence is released. Report the failed checks and use complete official and historical evidence only.

## Defer only new Final Robustness follow-ups

The scheduling hold is separate from dispatcher replacement. On the reviewed production build, `correction/graph.py` registers the spacing work and `final-routing`. The latter creates the development-only plan in `common/additional.json` and is a prerequisite of the Final seal. In `correction/studies.py`, completion of III registers a different entry named `conditional` with kind `branch-start`. It is the **only** route into `conditional.next_block` for the first new block. No mandatory job needs this entry.

Two additive scheduling rules hold this precise entry in `wait-presentation` at registration and prevent a claim or requeue. No descendant training, advancement or optional fresh assessment can be created through the held entry. Deployment refuses a changed build or admission schema, active or attempted entry, existing descendants, changed prerequisites, competing writer or gate discrepancy. Neither the native triggers nor any scientific source files change. A zero-attempt hold carries no receipt. It is never recorded as success, a negative finding, or an operational-timeout result.

```bash
# Run inside extras. Status is read-only.
python3 -B -m presentation_evidence.followups status
# Installation requires the reviewed schedule, verified permissions and a quiet admission boundary.
python3 -B -m presentation_evidence.followups defer
```

The private presentation refresh copies the full agenda and route, source digests, original receipt hashes and exact dependencies under `rl-presentation-local/execution-v2/final-followups/` once the real plan is ready. A conflicting archive fails closed. During the handoff, only a single held entry with this verified evidence and all prerequisites complete can be discounted from pending demand. Every other unfinished task still blocks the switch. The existing G1–G10 checks, mandatory release and original method budgets, including I depth and II–III, remain authoritative.

The hold is durable. There is no automatic post-presentation launch. For an explicitly authorized reversal while the original service owns admissions, `python3 -B -m presentation_evidence.followups release` removes only these two checksum-verified rules and makes an unattempted entry eligible under its original dependencies and permissions. Never issue this during the presentation window. Once the original execution window has closed, use the saved agenda in a separately authorized continuation with fresh timing and unchanged scientific controls. Do not change historical deadlines or mark the original entry done. If ownership has transferred, first reconcile the new dispatcher in protected-only mode. Do not reopen generic HPO as part of branch recovery.
