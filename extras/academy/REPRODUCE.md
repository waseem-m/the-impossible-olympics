# Reproducing the Academy

## Check the published study

The HTML players work from a downloaded directory without Python or a network. Leave the adjacent media folders in place for the [screening room](classroom/index.html). Each of the other three interactive pages embeds its own data. Treat this work as a development study. All random starts here come from the new Academy specifications.

From `extras/` run **`./academy/check_release`** for the study tests, published tables, films, quiz and players. With Live Arena in the same checkout the command also checks both live games and repeats five receipts. Use **`./academy/check_release --deep 8`** to include all 441 lessons, 33 live challenges and 10,752 graduation races with up to eight simultaneous workers on the last check. The longer command needs the combined checkout. Each invocation writes its own checks under `results/academy/`. Both run on CPU without training, the original study data bank or a network connection.

For simulation use the repository's [Linux setup](../../README.md) with Python 3.12, [pinned packages](../requirements.txt), the supplied Gymnasium and Stable-Baselines3 packages, and a compatible CPU version of PyTorch. Run from `extras/` unless noted. Use `OLYMPICS_PYTHON` for an external interpreter. The two launchers set the import paths and thread counts. `./live/run` puts the working directory inside `extras/live/` so its examples use one additional `../`. Keep Python assertions enabled. Node tests use built-in modules. FFmpeg and ffprobe are needed for movie production and verification.

```bash
export CUDA_VISIBLE_DEVICES=""
python3 academy/check_pilots.py
python3 academy/workload.py --check academy/evidence/workload.json
./live/run -m unittest -v academy.test_plan academy.test_academy academy.test_examine \
  academy.test_analysis academy.test_signals academy.test_projection academy.test_validate \
  academy.test_workload academy.test_cases academy.test_early academy.test_umpire academy.test_exploration \
  academy.test_parallel academy.test_bell
./run -m academy.validate
./run -m academy.cue_check
./run -m academy.clock_check academy/evidence/clock --verify
./run -m academy.book academy/evidence/confirm.npz academy/classroom/Report_Card.html --verify
./run -m academy.theatre --verify
node academy/check_theatre.js academy/classroom/index.html
node academy/check_lab.js academy/classroom/Academy.html
node academy/check_book.js academy/classroom/Report_Card.html academy/evidence/summary/head_to_head.csv
node academy/check_jury.js academy/classroom/Jury.html
```

The validator checks the study plan and original source locks, skill assignments, counts, hashes, schedules, actor provenance, paired contrasts, interval calculations, sign randomization and secondary tables. Some tables are regenerated with the identical analysis code. The integer sign test and paired interval reconstruction are independent checks. The validator never fits a policy. Exact file digests depend on the specified versions. A passing checksum verifies internal agreement, without proving the scientific assumptions.

### Physics checks from public actors

Use a **new** output location each time. These commands reintegrate existing checkpoints. The last is the expensive check. Choose a lower or higher worker count to suit the machine.

```bash
mkdir -p results/academy
./run -m academy.export academy/athletes --verify
./run -m academy.export academy/graduates --verify
./run -m academy.projection academy/classroom/Academy.html
./live/run -m academy.flight_proof
./live/run -m academy.cinema ../academy/films --verify
./live/run -m academy.jury ../academy/classroom --verify --qa ../results/academy/anchors.json
node academy/check_jury.js academy/classroom/Jury.html results/academy/anchors.json
./run -m academy.umpire results/academy/one-check --published --seeds 3301 --workers 2
./run -m academy.margin_check --verify --workers 4
./run -m academy.umpire results/academy/all-checks --published --workers 8
```

The two actor libraries contain deterministic means. Training from scratch is needed to reconstruct value networks, optimizer dynamics, full histories, training log diagnostics, alternate-rate policies, early checkpoints beyond the public selection and new transfer branches. There is no need to open any previous evaluation bank. For optional CUDA and CPU numerical checks and measures of actual concurrency see [local compute](COMPUTE.md).

The separate [Flight School library](evidence/flight/manifest.json) contains 14 deterministic pilot actors, outside the seven-schedule comparison. The [verifier](flight_proof.py) reconstructs the two vertical-jump curves and checks the exact 336-row table hash, the 14 summary rows and the three filmed pose histories. The film credits retain the original full checkpoint digests. For an optional new 1080p copy run `./live/run -m academy.flight_proof --render ../results/academy/flight-copy`. With the original pilot checkpoints available locally, `--export ../results/academy/flight-library` also creates a fresh compact library and compares motor commands with the full checkpoints.

## Repeat training in a separate working copy

Use a new `results/academy/` and keep the published evidence unchanged. Run the [feasibility and rate-selection sequence](PILOT_RESULTS.md) first to repeat the design process. To reproduce only the prospective comparison, use the recorded choice as shown below. The screen used seeds 3201 and 3202. The confirmatory comparisons within this development study use 3301 through 3316. They do not change the earlier project protocol.

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
mkdir -p results/academy
if [[ ! -e results/academy/choice.json ]]; then
  cp academy/evidence/choice.json results/academy/choice.json
fi
sha256sum --check --quiet academy/evidence/confirm.sha256
coaches=(direct ramp academy mix revisit no-up run-first)
blocks=({3301..3316})
settings=(--slots 384 --floor .00004 --hold .50 --gamma .993 --lam .965 --interval 24 --version 2)
./run -m academy.train confirm --arms "${coaches[@]}" --seeds "${blocks[@]}" \
  --workers 16 --lr .00022 "${settings[@]}"
./run -m academy.checks confirm --seeds "${blocks[@]}" --slots 384
./run -m academy.exploration results/academy
for first in 3301 3303; do
  ./run -m academy.train sensitivity --arms "${coaches[@]}" --seeds "$first" "$((first+1))" \
    --workers 4 --lr .00034 "${settings[@]}"
done
```

The recorded execution ran primary and alternate-rate workers concurrently. These commands give the same job definitions in serial batches. Different concurrency affects elapsed time. In either case every coach gets 16 simulator streams. If a process is interrupted, preserve the partial files in a separate directory. Use the same seed and settings for missing jobs. A saved mean actor cannot restore the training state. Do not overwrite a complete trial or add an interrupted copy as a second replicate.

### Exams and branches

```bash
./run -m academy.examine confirm --slots 384 --workers 12
./run -m academy.tables confirm --slots 384
./run -m academy.analysis results/academy/confirm.npz results/academy/summary
./run -m academy.rates --blocks 4 --workers 8
./run -m academy.signals --workers 8
./run -m academy.transfer confirm transfer --slots 384 --rate .00022 --workers 12
./run -m academy.umpire results/academy/umpire --workers 8
sha256sum --check --quiet academy/evidence/confirm.sha256
```

For concurrent grading use `--seeds` on `academy.examine` with complete, non-overlapping blocks. The released study started grading completed cohorts during training. Each grade file is exclusive to one seed and protected by its own digest. Once all grades exist, run the packing and analysis commands once. The transfer analysis starts new training branches from the specified mean weights. Critics, exploration spreads and optimizer state reset. The [protocol](PROTOCOL.md) lists their separate budgets.

The native graduation check also ran in three disjoint batches, training seeds 3301–3310, 3311–3314 and 3315–3316. They were combined in seed order. The single `academy.umpire` command above performs the same operations on the training archive. The deep release check repeats the full set in one run from the public mean policies and compares every CSV and flag byte.

To overlap transfer practice with other primary fits, optionally run the command below when all seven schedules for both specified seeds are complete. Choose disjoint seed numbers for each invocation. `academy.early` checks the original ledgers and calls the same `transfer.fit` function on exactly the seven planned restarts per seed. It refuses to touch an existing restart directory. It neither scores branches nor writes aggregate tables.

```bash
sha256sum --check --quiet academy/evidence/confirm.sha256
nice -n 10 ./run -m academy.early --seeds 3301 3302 --workers 1
```

Wait for all such fits to finish before running the full `academy.transfer` command above. It checks and reuses completed restart files, completes any remaining seeds and scores the entire cohort together. The sequential route with only `academy.transfer` has the same jobs. Keep spare CPU capacity for the desktop when running training, grading and live races together.

Compare reproduced numerical tables with `academy/evidence/summary/`, `signals/`, `rate-test/` and `transfer/`. Time columns and archive hashes can depend on the machine. Raw archives remain local. The compact evidence uses numeric and string arrays readable with `allow_pickle=False`.

### Exploration diagnostics

Section 04 of the report card uses [eight-unit windows](exploration.py) in the primary training logs. This descriptive view was added during the experiment. It has no effect on policy selection, the study plan or the four main comparisons. The [exploration table](evidence/exploration.csv) and primary training ledger must sit beside the exam archive when generating the report card.

* **Sampling spread** uses all six learned standard deviations from the checkpoint at each boundary, including 0.50 at initialization. The figure displays their arithmetic mean. We checked this against the policy logger at all 16 later boundaries. The per-motor column order follows the [body XML](../live/models/walker2d.xml).
* **Motor limits** counts scalar action samples with magnitude above one in the preceding eight units. This uses 384 rollouts × 2,048 decisions × 6 motors per student. An extreme mean can drive saturation even as the spread shrinks.
* **PPO ratio clipping** counts joint action ratios outside the interval [0.8, 1.2] across minibatches. The [optimizer](../vendor/stable_baselines3/ppo/ppo.py) evaluates each rollout sample in seven epochs, for 5,505,024 checks per student in the same period. A ratio outside this range need not select the clipped objective. That depends on the sign of the advantage.

The checker recovers integer counts from the logged fractions, verifies that each update has the expected denominator and checks reconstructed averages against each full-run ledger entry. With only the public files, `./run -m academy.exploration academy/evidence --verify` checks the totals and final spread. Regenerating all intermediate values requires the original training logs and policy checkpoints. Action noise, clipping and coverage of useful states are different quantities. These diagnostics cannot establish whether increasing exploration would help.

The separate [cue audit](CUE_AUDIT.md) examines sensitivity to command inputs that were zero throughout practice. It can reproduce each graduate's first action contrast from the public actors.

### Classroom exports

The [deployment guide](DEPLOYMENT.md) covers the live bridge and optional private libraries. Run the following in a checkout that also has the newly trained raw checkpoints. Movie generation from the public actors reads the published summary inputs by default. To compare a fresh experiment, pass `--signals ../results/academy/signals --exam ../results/academy/confirm.npz` and `--library ../results/academy/library` to the movie command.

```bash
./run -m academy.export results/academy/library --seeds 3301
./run -m academy.export results/academy/graduates --seeds $(seq 3302 3316) --units 64 128
./live/run -m academy.replay confirm 3301 384 333001 classroom --workers 4
./run -m academy.book results/academy/confirm.npz results/academy/Report_Card.html
./live/run -m academy.cinema ../results/academy/films-new
./live/run -m academy.jury ../results/academy/quiz-new
```

The quiz uses the complete published exam and both published libraries. It applies the fixed [outcome selection](JURY.md). Keep the full comparison beside any illustrative example. Neither choosing a coach in class nor changing an Arena race can modify a policy or an exam record.

The head-to-head view in the report card pairs every graduation start in its original order. The curves count those with a legal finish by each instant. The cursor starts at the prespecified eight-second checkpoint. Other cursor positions are descriptive. Double failures award no medal. Empty time comparisons stay empty. The separate [browser test](check_book.js) compares the curves' underlying finish records with all 672 ordered pair summaries.

### Regenerate the study PDF

First check the [published file digests](report.sha256) with `sha256sum --quiet --check academy/report.sha256`. This includes the paper, interpretation, report code, input tables and cover film. It is part of `./academy/check_release`. The separate checks above recompute the science.

The [report](report.py) uses the published archive and tables, one frame from the verified Graduation Day screening copy, the bundled Lato fonts and reviewed interpretations tied to the exam hash in [reading.json](reading.json). Use ReportLab 5.1.0 in your isolated project environment. The [public data check](report_data.py) has no ReportLab dependency. A successful rebuild should preserve the tables and labels. Exact PDF bytes depend on the software stack.

```bash
./run -m academy.report_data
./run -m academy.report results/academy/check-report.pdf
pdfinfo results/academy/check-report.pdf
```

The PDF contains 12 pages. Rendering needs FFmpeg. Only the last inspection command needs Poppler. A fresh experiment needs a new interpretation and evidence hash. The rendering code refuses to attach the old captions to a different primary archive.

### The second clock

This [post-rehearsal experiment](CLOCK.md) is independent of the primary comparisons. It uses public frozen mean weights and 24 new development starts. The normal lane is resimulated with the original examiner for every pair. Compare `starts.csv`, `blocks.csv` and `effects.csv` byte for byte on the reference stack. The companion film uses the preassigned classroom start, outside the 24 new starts. Its close-up shows synchronized samples at one tenth speed with a hold at the first contact in the slower-cue lane. The film reads the published paired results.

```bash
./run -m academy.clock_check results/academy/new-clock --workers 6
./run -m academy.clock_check results/academy/new-clock --verify
./live/run -m academy.clock_film ../results/academy/clock-preview --preview
./live/run -m academy.clock_film ../results/academy/clock-movie
./live/run -m academy.clock_film ../academy/films --verify
```

### Live exhibition film

[The lane swap](DEPLOYMENT.md) uses the real-time player library to rerun three recorded classroom challenges. From a checkout with both features run the following. A separate live checkout works too. In that case, use the live checkout's `./live/run` and the absolute path to this branch's `lane_swap.py` in place of `-m academy.lane_swap`. Point the output to a new folder.

```bash
./live/run -m academy.lane_swap ../results/academy/lane-frames --preview
./live/run -m academy.lane_swap ../results/academy/lane-film
./live/run -m academy.lane_swap ../academy/films --verify
```

The verifier compares the recorded tickets, per-lane hashes, film metadata, the complete common trajectory and the published movie digest. Re-encoding video on another FFmpeg build can change bytes.

## Live 24 m classroom final

Use a checkout containing both the Academy and [Live Arena](https://github.com/waseem-m/the-impossible-olympics/pull/8). The field here uses the three-bar Academy task and its original reset, time limit and judge. The main Arena has a separate reset convention and lets the audience vary physics during longer exhibitions. No live result is added to the study tables.

```bash
./academy/play
./academy/play --clock
./academy/play --seed 3316 --unit 64 --key 35000317
./academy/play --verify results/academy/live-finals/NAME.json
./live/run -m unittest -v academy.test_match
SDL_VIDEODRIVER=dummy ./live/run -m academy.match_timing ../results/academy/local-pace.jsonl
```

With separate checkouts, set `OLYMPICS_ARENA` to the absolute path of the live checkout's `extras` directory for the launcher. The unit tests and timing command above expect both features in the same checkout. Use the same interpreter for both features.

* Pick one training seed with the arrow keys. U selects halfway or graduation. Press Q to swap the preset lineup, or use keys 1–3 to change individual coaches. All lanes use one common starting state. R draws a new key in 35000000–35999999. D restores 333001. This is the original filmed exam start.
* C switches between the final and [two clock signals](CLOCK.md). In the paired view 1 changes the coach in both lanes. A percentage is the normalized time remaining at the last motor command. The actual deadline is always 12 s.
* Press Space to start or pause, S to toggle quarter speed, F to toggle full screen, Esc to return or quit. The hit flag shows registered contact. The final ruling also checks the complete geometry. A clean bar may still fail the flight or landing test. Earlier failed bars remain disqualifying.
* After a finish, Space or S replays the actual history. During replay, the left and right arrows pause and move by a **single 2 ms physics sample**. R simulates the race again. Each fresh completed race creates an exclusive JSON receipt in `results/academy/live-finals/`. Use the actual file name in place of NAME above. Verification repeats every command from reset and compares policy fingerprints, all motor and pose digests, bar rulings and the winner list. Give `--folder` a writable directory to move new receipts elsewhere.

The [loaded laptop check](evidence/final-load.jsonl) measured 755 of 759 possible display updates across both finals under concurrent grading. All 3,746 decisions matched on replay. SDL used a headless software display. Check the physical projector separately.

## Portable classroom copy

Use `python3 academy/package.py` with the verified live revision in this repository's Git history. It exports a specific set of tracked simulation files, six-motor checkpoints, swimmer controllers, assets and notices. The packer never copies a working tree or a training directory wholesale. It checks file hashes after compression. The live app needs the Linux environment above. The HTML components run offline without an installation.

```bash
live=2b7a4c72bb99de0d8845d448b88c4ac64654946e
python3 academy/package.py results/academy/player-only.zip --runtime-only --live-ref "$live"
python3 academy/package.py results/academy/practice.zip --with-students --live-ref "$live"
```

The second command adds all 63 classroom actors, the three live challenges with their receipts and the recorded lesson player. These two compact versions need only the two feature revisions in Git. Neither needs a local training archive or a full-resolution release.

To make the **complete 720p classroom package** without private training folders or film masters, use the Academy checkout and a local revision that contains both the live and recorded Arena. The command below uses the main revision after the live merge. In a combined checkout with both features verified you can also use `--live-ref HEAD`. The command uses only the Python standard library and Git. Extract the entire folder before opening `Olympics/runtime/academy/classroom/index.html`. The recorded Arena is at `Olympics/arena/Arena.html`.

```bash
mkdir -p results/academy
python3 academy/package.py results/academy/screening.zip --screening \
  --live-ref 1ba43d38b2f99e9cb73b1dd193b396bdd78f5ba5
```

The full local release additionally uses the existing `arena/Arena.html` fallback and a sibling `academy/` containing the five 1080p movies, generated pages, study PDF and Jury.json. Place those two directories under a fresh release location. Use `./run -m academy.theatre --masters PATH_TO_RELEASE/academy` to regenerate the local index with matching paths. Then use `python3 academy/package.py results/academy/class.zip --release PATH_TO_RELEASE --live-ref "$live"`. In the extracted `Olympics/` folder run `sha256sum -c CHECKSUMS` and read `START_HERE.txt`. The full version adds the 24 m game and 210 further halfway and final checkpoints. These can also enter the main Arena via `runtime/arena_runtime/play --library runtime/academy/graduates`. If the live commit is unavailable on a shallow clone, fetch the [live branch](https://github.com/waseem-m/the-impossible-olympics/pull/8) or specify a separately verified revision containing it.
