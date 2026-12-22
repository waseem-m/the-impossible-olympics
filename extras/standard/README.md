# One track, different histories

A development benchmark and replication package for the [PR 16 research snapshot](https://github.com/waseem-m/the-impossible-olympics/pull/16). The original Academy, Memory Coach, double-duration, expert, cue, adversarial and rematch studies retain their own locked results. This package never needs the championship evaluation bank.

* [Prospective protocol](PROTOCOL.md) and [course manifest](courses.json) were committed at 82c0647. The [independent career addendum](HISTORIES.md) was committed at b051f54. The main measurement implementation was committed at b9b5546.
* [Fairness matrix and comparison boundaries](FAIRNESS.md) covers information, physics, training objectives, tuning, exposure, ancestry and the difference between external and self-teaching.
* The results change separately. Keep this branch and the evidence change together for review. Use the registers in the evidence package to match each result to the exact code revision.

## Recalculate public results

Run from `extras/` with Python and NumPy from the project environment. Leave assertions enabled. These commands do not start training, generate test states in MuJoCo or modify any recorded outcome.

```sh
./run -m standard.courses
./run -m unittest standard.test_review test_archive_store
./run -m standard.review
```

The last command needs the companion `standard/evidence/` directory. It checks file digests, rollout budgets, initialization and teacher ancestry, reset parity, disjoint opportunities, validation-only selection and repeated units. It regenerates tables from compressed observations in a temporary directory. Pin the versions in `records/seal.json` for bitwise comparisons. A digest detects changes relative to the committed record. It cannot establish that an unobserved historical run was correctly executed.

## Original research workspace

The following commands document the production procedure. **Do not repeat a final exam to select a model.** Reproduce in a fresh namespace after staging the exact private research archives. Keep the same relative names under `OLYMPICS_WORKSPACE`. The development files include large and private artifacts deliberately omitted from Git.

| Directory within workspace | Purpose |
|---|---|
| `olympic-standards/extras` | This checkout, including the tracked historical decision ledger |
| `extras/results` | Historical specialists, configurations, logs and policy snapshots |
| `the-impossible-olympics/extras/results/academy/confirm` | Original independent Academy fits |
| `memory-release/extras` | Completed Memory study, seven-strategy extension and duration releases based on c2eb802 |
| `hurdle-clinic/extras` | dc55ad6, including the previously reconstructed specialist stage |
| `athlete-teacher/extras` | e457c87, rematch, student heads and opening programs |
| `cues-release/extras` | The independent clock and cue study based on f7c870e, used only by the local release handoff |

Use the project environment with CPU-only, single-threaded PyTorch, MuJoCo and SB3. `./run` sets the import paths and thread limits. Set `OLYMPICS_PYTHON` to an existing project interpreter. Do not change a live checkout or active package versions. In the lab, [storage defaults](../STORAGE.md) keep high-volume products on the shared SSD partition. Set `STANDARDS_OUT` to a fresh absolute directory under the workspace for a new replication. The private cache for repeatedly used policy tensors, update logs and status receipts stays local. Use an idle Linux scheduling class and idle I/O in a system with existing experiments. Respect other users' allocations.

```sh
export CUDA_VISIBLE_DEVICES=''
export OLYMPICS_RESERVE_GIB=45
./run -m standard.courses
./run -c 'from archive_store import bind; from standard.files import OUT; [bind(OUT/k) for k in ("trials","continuations","replications","factorial","frozen","delivery")]'
./run -m standard.history
./run -m standard.origins
./run -m standard.catalog academy specialist clinic rematch
./run -m standard.preflight
./run -m unittest standard.test_standard standard.test_review test_archive_store
./run -m standard.proof race
./run -m standard.proof optimizer
```

The 36 engineering configurations and 17 policy checks cover original and specialist sensors, transitions, experimental arms and controller programs. Some early specialist snapshots only have disjoint engineering checks. The historical traces are compared wherever available. The 72 disjoint trials exercise independent workers and the storage layer. The optimizer proof uses 6,144 disposable training decisions, with no scores entering selection.

### P0 and P1–P2

The local `finish_locked` module is a one-time consumer for the specific interrupted December workspace. It waits for previous receipt files, copies completed fits only, and calls the unchanged upstream scoring scripts. Do not run it on fresh data or on a second console. The subsequent stages need full locked releases. The six-career resource gate requires the actual successful long-study and release receipts under `handoff/`. For a reproduction with completed sources preserve the matching upstream run records. Never manufacture a readiness flag.

```sh
./run -m standard.catalog memory double
./run -m standard.pipeline main validation --workers 12
./run -m standard.replication academy screen --workers 4
```

The pipeline requires the exact registered roster. It builds a content-addressed shard once per distinct deployment and panel block. An identical deployed policy can have several roles, for example endpoint and validation winner. The selector reads only 24 validation outcomes per eligible snapshot. A sealed selection binds every participant and the validation receipts to the frozen manifest, environment and engine. Replacing a checkpoint, a role or a scoring program invalidates the lock. The Academy screen uses the locked curves and separate confirmation keys.

### P3 and P4

```sh
./run -m standard.controls parity
./run -m standard.controls common --workers 4
./run -m standard.restore adam
./run -m standard.controls resume --workers 4
./run -m standard.catalog controls
./run -m standard.pipeline controls validation --workers 4

./run -m standard.replication academy train --workers 4
./run -m standard.restore careers --workers 6
./run -m standard.replication specialist screen --workers 4
./run -m standard.replication specialist train --workers 6
./run -m standard.catalog replication
./run -m standard.pipeline replication validation --workers 6
```

The historical replay must reproduce the first rollout, all 1,792 numeric progress records apart from wall time and every original policy checkpoint. The recovered checkpoint must include 86,016 Adam steps. The matched comparison has a different objective and fresh optimizer. The parity job is a single engineering replay of archived PPO, charged separately. All existing rematch outcomes are retained.

### Examination, reporting and the independent P5 pilot

```sh
for cohort in main controls replication
do
    ./run -m standard.pipeline "$cohort" final --workers 12
done
./run -m standard.pipeline controls noise --workers 8
./run -m standard.distribute results/standard/delivery/records
./run -m standard.review --source results/standard/delivery/records --write results/standard/delivery/tables
./run -m standard.factorial --workers 4
```

The output arguments in the example assume the default `STANDARDS_OUT`. The separate P5 program uses only fresh development keys and writes its own gate. It never launches an expansion. Pilot results belong in their own appendix.

## How to read the measurements

* `records/inventory.csv.gz` identifies all eligible snapshots, settings, root, increment, base cost and source hash. `participants.csv.gz` maps hash to exam role. `curves.csv` gives opportunity counts and validation decisions by run. Mark values have different units across cohorts. Compare `decisions`, not the checkpoint file name.
* `records/final.csv.gz` has one row per distinct deployed actor, course and reset. Each abbreviated actor maps unambiguously to a full inventory digest. Finish and stop are 2 ms ticks. Blank finish means disqualified. Primary status is exclusive. Fall and contact may both be present. `noise.csv.gz` is a paired diagnostic with the same Gaussian innovations for each controller. `validation.csv.gz` is separate.
* `board.csv` reports athlete performance by family and role. Only `comparisons.csv` contains the predeclared 14-comparison testing family. See `head_to_head_by_unit.csv` and `units.csv` before interpreting an average. The fixed-Spring comparison holds that specialist constant across all competing seeds. Intervals there cannot describe variation across Spring histories.
* `area.csv` and `validation_curves.csv` summarize within-budget validation trajectories. Chords have only two measurements. `selection_effect.csv` estimates out-of-sample changes on the common examination. These are descriptive. Raw fractions, percentage-point differences, seconds, metres and ticks have separate columns.
* `recovery.csv` counts returns to success conditional on the earlier and later outcomes. `recovery_by_unit.csv` exposes denominators per history. A gain on a previously failed start does not establish a novel motor skill. A pooled bucket fraction weights histories by their numbers of eligible starts. Use the paired career contrasts for method comparisons.
* `judging.csv` separates an 8 ms approximation from a full 2 ms endpoint check, solver hits and a swept interpolation sensitivity check. None of the sensitivity analyses changes the original rulings. The simulator and both judges still share body geometry and numerical conventions.
* `simulation_cost.csv` counts unique shards in lexical order, crediting reused work once. Sum distinct rows for the physical budget. Worker CPU excludes setup and coordinator time. Parallel wall times cannot be added to infer elapsed project time.

The delivery checks retain SHA-256 references to each original shard and records of action and pose hashes. Full trace hashes, optimizer files, live buffers and raw practice archives remain in the research workspace. Public files support independent recomputation of the reported comparisons. Regenerating every motion from scratch also requires the original private inputs.
