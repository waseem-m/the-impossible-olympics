# Reproducing the specialist events

Use the **extras** folder as your working directory. These procedures are independent of the original project's evaluation files. The historical development checkpoints under `live` are the starting material. The archive separates the exported classroom roster, the search history, the raw comparison and the movies.

## Which folder did you receive?

| Edition | Watching | Local evidence |
|---|---|---|
| Private GitHub checkout | Open `demo/videos.html` at the repository root. Start `demo/index.html` for the field lab. | Source, methods, reports, roster, analysis tables, scorebook and compact examples. The full web templates in `extras` reference generated files outside this checkout. |
| `Extras_Classroom.zip` | Extract the whole ZIP and open `extras/START_HERE.html`. | Full cinema, offline laboratories, Live, result tables and test fixtures. |
| `Extras_Research.zip` or the complete workstation folder | The same player and simulator. | All practice checkpoints, training records, activation checks, selection records and analysis. Only this edition supports rechecking the original training evidence in place. |

Run from `extras` in all three cases. Each package supports one read-only check using only Python 3.12. Choose the command matching your copy. Append `--replay` and replace `python3` by `./run` to re-simulate the eight filmed events in the project environment.

```bash
python3 tools/verify.py --edition github
python3 tools/verify.py --edition classroom
python3 tools/verify.py --edition research
```

The first check reads the comparison lock, verifies code and policy hashes, checks the training ledger totals, recomputes which candidate wins each role from the selection tables and verifies the eight 20-second event films. Classroom and Research additionally rescore the obstacle certificates and check distance and recovery arithmetic over all paired starts. Research also checks every locked comparison checkpoint. Hashes connect files in a release. Run numerical and physics tests separately.

## Just watch or play

In either full edition, open `START_HERE.html` to watch. All video, JS, fonts and images are local. The separate `height.html` loads prerecorded physical poses. Use [the presenter notes](SHOW.md) for the suggested order and questions. Click the event shortcuts above the film to go straight to swimming, either hurdler or biped running. Open individual H.264/AAC files under `films` if the browser cannot play MP4. Preserve the relative directory structure when copying the folder.

To play a new simulation in an installed Linux environment, run `./play` or see the [stadium keys](live/README.md). Training is never required by the player. A noninteractive SDL test is available with `./play --event walk --smoke`. The smoke test uses the dummy display and finishes and verifies a race without opening a desktop window.

## Independent Python environment

Development used Linux, Python 3.12, a CPU backend, the versions in `requirements.txt` and the source subset in `vendor`. The wrappers set the import paths and limit BLAS and PyTorch threads. They look for `OLYMPICS_PYTHON`, then a local `.venv`, then the parent project's interpreter. The original workstation already has a usable interpreter. For a new installation with package access, create a separate environment.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install reportlab==5.1.0
./run -c "import torch,mujoco,gymnasium,stable_baselines3 as sb; print(torch.__version__,mujoco.__version__,gymnasium.__version__,sb.__version__)"
```

ReportLab is only needed to typeset the supplement. The original workstation also supports a local ReportLab install at `.report-deps`. Use SDL2 for the desktop session, system FFmpeg including libx264 and ffprobe to encode and inspect the films, Node for the offline player checks, Poppler for inspecting the PDF, and Python's system Rsvg bindings for the optional SVG raster check. Python OpenCV supplies drawing without its own GUI. Research and demo motion come from MuJoCo. No OpenGL display, CUDA or external web service is necessary.

The shipped `run`, `play` and `live/run` files are Unix executables. If unpacking discards their executable bits, use `chmod +x run play live/run`. All examples assume the shell is in this folder. The launchers change to the project root or the live source directory before starting Python. Use new result paths for independent checks.

## Verify without training

All three editions support the test suite and the Live smoke tests. The latter include a mid-race audience vote before the hurdle height is observable.

```bash
./run -m unittest discover -s tests -v
./play --event cat --lab 3 --middle-cm 32 --seed 81001 --smoke
./play --event walk --audience --smoke
./play --event mix --smoke
```

Only in the GitHub checkout, run `python3 tools/source_edition.py --verify --media` inside `extras`. This also decodes the presentation copies from the original running study. The extension uses each edition’s local transcodes or masters. To open the filmed swim as a verified replay in GitHub use `./play --replay ../demo/films/race-pool.mp4`. In a full edition use `./play --replay films/race-pool.mp4`.

**Full classroom or research copy.** The following checks exercise the actual JavaScript with the distributed local assets. The Node checks simulate the controls without a browser. For a venue-specific display and sound check open `check.html` in the presentation browser.

```bash
python3 tools/links.py
for test in lab grid program book quiz course late notice basin progress ready
do
    node "tools/${test}_check.js" || exit 1
done
for test in quiz course late
do
    node "tools/${test}_check.js" --practice || exit 1
done
```

**Complete research copy.** The next commands verify the actual run files and locked policy selections. `compare.py audit` checks the counts, digests, planned branches, and provenance of the checkpoints for each role.

```bash
./run ledger.py
./run tools/screens.py --check
./run tools/shortlist.py audit
./run tools/choose.py
./run compare.py check
./run compare.py audit
./run sweep.py check
./run tools/positions.py --audit
./run tools/development.py --audit
./run tools/order_progress.py check
for test in length timing spacing discount posture classroom courses late notice basin first_command
do
    ./run "tools/$test.py" --check || exit 1
done
```

To repeat heavier audits, supply fresh output folders. These commands create no new policies. The rollout audit initializes a disposable copy of each model, collects the first stochastic batch with the recorded seed, compares eight hashes and exits before the first update.

```bash
./run tools/matching.py --out tmp/paired-again
./run tools/resample.py --out tmp/first-again -j 4
./run tools/reference.py tmp/reference-again
./run tools/verify_worlds.py tmp/worlds-again -j 3
./run tools/spread.py --out tmp/spread-again -j 3
./run tools/media_check.py --out tmp/media-again -j 2
./run impact.py --high --out tmp/contact-again
```

To reproduce a single height test on another development start, use a source name from `design/choices.json`, without the `results/` prefix or `.pt` suffix. The first example uses the early cat checkpoint. These commands keep every branch to the true stop. Omitting `--complete` in a probe is a shorter development screen.

```bash
./run probe.py tmp/cue-first cat adaptive1/jump/1280 --key 91010 --complete --retain
./run probe.py tmp/cue-later cat adaptive1/jump/1280 --key 91010 --complete --bar 3 --retain
./run tools/landing_report.py tmp/momentum timing/margin/640 settle/stride/256 adapt/low/384 touch/full/128 -n 16 -j 2
```

## Recompute the frozen comparisons

`design/lock.json` contains the chosen checkpoints, input and decision rules, hashes and the complete set of branches. `compare.py check` verifies it before computation. The 100 new paired starts are IDs 94001–94100. A second, descriptive sweep uses 92501–92524. Neither operation changes a decision about training or which policy represents an event. The package requires no files from any earlier study bank.

```bash
./run compare.py run -j 8 --out tmp/repeat
./run compare.py audit --out tmp/repeat
./run findings.py --data tmp/repeat --dest tmp/repeat-statistics
./run sweep.py run -j 8 --out tmp/repeat-grid
```

Compare the resulting CSVs to `results/comparison`, `results/analysis` and `results/height_grid`. The audit expects one row per planned start and condition, seven hurdle rows per race and the correct branch counts. Subfolders of `results/selection` are development checks. They include short screens that deliberately omit the expensive flight or gait audit. Read the local plan and the `full`, `fast` and `complete` flags before interpreting them. Do not use a missing diagnostic as a zero.

## Rebuilding the learning runs

Use a separate directory. `tools/rebuild.py` defaults to planning only. It resolves all dependencies including starts captured from earlier policies. Passing `--copy` creates a new source tree with the historical base checkpoints and an empty results area. A small sample under `tests/fixtures` can be read by regression tests only. It cannot initialize any new policy. The command below first prints the full plan, then builds an isolated copy and prints a plan for the landing continuation. Use a fresh destination on each attempt.

```bash
./run tools/rebuild.py
./run tools/rebuild.py --copy tmp/reproduction touch/full
```

To execute instead, select a fresh destination. The first version below trains a single swimmer. The second runs **the whole exploration**, including weak and unsuccessful configurations. Review the ledger for the CPU cost before running it.

```bash
./run tools/rebuild.py --copy tmp/swim-repeat --train -j 1 swim2/lane2
./run tools/rebuild.py --copy tmp/full-repeat --train -j 6
```

For a populated independent copy the same training plan skips completed, matching configurations. A numerical failure or interrupted job without a completion file is left intact. Preserve that attempt in a separate archive before retrying. This is an at-the-batch-start reproduction procedure, with no claim of exact optimizer resumption from the playback checkpoints. Once the full isolated plan finishes, use its `run` wrapper and an explicit absolute `OLYMPICS_PYTHON` if needed. To measure those *new* policies, run `./run ledger.py --out results/ledger` and then `./run compare.py seal`, `./run compare.py live`, `./run compare.py run`, `./run compare.py audit`, `./run findings.py` and `./run sweep.py run` **in that independent copy**. The included release already has a lock.

PPO jobs were launched in batches as the design evolved. A worker can have loaded an earlier module before a later job in its queue recorded the on-disk source hashes. Use the configuration, parent and step-zero tensor checks, the saved first-batch hashes and the version history together. The step-zero audit checks replay of the sampled batch. It cannot prove that every future optimization step will match. Floating point order, builds and hardware can affect contact dynamics over a long race.

## Rebuilding the supporting results

The recorded proposal and the selection stage are distinct from the 100-start comparison. In a clean full rebuild, `design/choices.json` provides the original roles. To reproduce the selection diagnostics in that copy, run the following before the comparison. The first command deliberately recreates the historical swimmer screen from its 23 original entries. The next command includes 48 further starts for the other finalists. The last command checks that the choices agree with these reruns.

```bash
./run survey.py results/selection/pool pool --start 91001 -n 24 -j 4
./run tools/shortlist.py run -j 8
./run tools/choose.py
```

If independent training differs numerically, retain the new ranks separately. Do not edit the supplied choices to make a match. `tools/choose.py --write` is for creating an initial choices file only, from the recorded development rankings in a new, unsealed experiment. Its lane assignment never reads the default film start.

For the principal secondary tables, use the following commands in the **fresh research copy**, after the comparison. Most commands deliberately refuse an existing destination. The fixed assignments come from `design`. The browser exporters write under `player`, and the launchers need the project environment.

```bash
mkdir -p player logs
./run tools/matching.py
./run tools/resample.py --out results/checks/all -j 4
./run tools/reference.py results/checks/reference
./run tools/verify_worlds.py results/checks/worlds -j 4
./run tools/spread.py -j 4
./run tools/positions.py -j 4
./run tools/development.py -j 4
./run tools/at_ground.py -j 4
./run tools/stepsize.py -j 4
./run tools/order_progress.py run -j 4
for test in timing length spacing discount work classroom courses late
do
    ./run "tools/$test.py" -j 4 || exit 1
done
./run tools/posture.py
./run tools/notice.py
./run tools/basin.py
./run tools/scorebook.py
./run tools/grid_export.py
```

### Sampling plan

| IDs | Use |
|---|---|
| 81001 | Default exhibition. Other selected film starts are identified on screen. |
| 901xx, 910xx, 920xx | Experiments, early screening and short tests |
| 92101–92124 | Time-step sensitivity |
| 92151–92174, 92201–92224 | Placement and learning curves |
| 92301–92348 | The last selection run for high racing, height response and biped running |
| 92501–92524 | Fine grid, 33 heights |
| 92601–92624, 92651–92698 | Height-order curves and shifted intervention times |
| 92701–92724, 92751–92774, 92801–92824 | Longer training, shifted course spacing and late height changes |
| 94001–94100 | Frozen specialist comparison. All starts stay in the denominator. |

Independent training streams use separate IDs. A new height on the same start, a later obstacle and another saved checkpoint from one run are dependent observations.

## Rendering and distribution

In the fresh copy, generate the race films with `./live/run field_film.py cat walk pool earth moon ice leg mix --preview` first. Inspect the contact sheets under `logs`. Run again without `--preview` to encode the films. Run `./live/run pool_lens.py` for the matched swimmer close-up, `./live/run stairs.py cat` and `./live/run stairs.py walk` for the hand-built seven-bar ladder. The camera code uses MuJoCo solver states at the indicated times. The integrated data and score certificates are independent of frame encoding. Review `films/NAME.json` beside each individual movie.

For the selected height specialists, run the following in a fresh research copy with the locked checkpoints. The first command writes the five filmed branches and the flat marker comparisons for each specialist. Keep the role label from the lock so the film records refer to the same test as the summary tables.

```bash
./run - <<'PY'
from compare import verify
from practice import OUT
from probe import group

plan = verify()
for task in ("cat", "walk"):
    entry, = [r for r in plan["probes"]["cue1"] if r[:2] == ["teach", task]]
    group([entry], [81001], OUT/"examples"/f"specialist-{task}-81001",
          workers=1, complete=True, retain=True)
PY
./live/run bar_film.py specialist-cat-81001 cat gauge-jumps --specialist
./live/run bar_film.py specialist-walk-81001 walk leap-jumps --specialist
```

After rendering the two full hurdle races and running `tools/at_ground.py`, use `./run tools/clearance.py` and `./run tools/clearance.py --check`. They replay start 81001 and apply the same between-step test to every credited hurdle in both films. The extra table counts complete runs where all seven sampled jumps also pass the interpolation check. This is a post hoc sensitivity analysis. It cannot change the primary scores, weights or selection.

For the one-centimetre test in a new training copy, first run `./run tools/lab_export.py walk order/walkshuffle1/384 81001 walk-shuffled-81001`. This writes a 33-height interactive recording and its audit. Then run `./live/run centimetre.py --preview` and `./live/run centimetre.py`. It will stop if the new training run yields a different result at the two heights. In the delivered archive the real three-branch playback audit is part of `tools/media_check.py`.

The small clean reconstruction copy is designed to rebuild training and comparisons. The complete archive also contains the exploratory examples used in the edited films. To recover the actual delivered cut, extract the included masters. To re-edit the three reels in a full copy, use a fresh output folder with `./run tools/assemble.py --out tmp/reels`. The assembler checks decoded video frames against the source chapters and rebuilds audio from cue lists. To re-typeset the report from the original analysis, choose a fresh output name with `./run report.py --out tmp/independent.pdf`.

Verify an original ZIP with `python3 tools/package.py --check /absolute/path/to/Extras_Classroom.zip` or use the Research ZIP. `sha256sum -c SHA256SUMS` from the delivery directory checks the external file list. The third file is a Git history bundle for the specialist extension. `git clone Extras_History.bundle source-history` recovers the tracked source history. The archives carry the generated results.

## Audit map

| Evidence | Location |
|---|---|
| Experiment decisions in sequence | `design/*.md` |
| Provisional screens, further development ranking and swimmer choice | `results/checks/screens/summary.csv`, `results/selection/shortlist/rank.csv` and `results/selection/pool/summary.csv` |
| Practice recipes, seeds and selected checkpoints | `design/*.json` |
| Effective SB3 values and source hashes | `results/BATCH/RUN/config.json` |
| Rollouts, learning rates, clip fraction, exploration and validation snapshots | `first.json`, `progress.csv` and `screen.csv` in the same run folder |
| Samples, environment periods, time and parent chains | `results/ledger/cost.csv` and `results/comparison/ancestry.csv` |
| Practice state origins and exclusions | `results/starts/*/setup.json` and `manifest.json` |
| Collision checks and shared-command tapes | `results/high-impact` and `results/impacts` |
| Per-start results and per-bar certificates | `results/comparison/*/starts.csv` and `bars.csv` |
| Pre-contact and marker contrasts | `results/comparison/cue*/branches.csv` and `paired.csv` |
| Across-start estimates, seed comparisons and recovery windows | `results/analysis` |
| Independent fine-height trials and plotted values | `results/height_grid` |
| Presentation replays, digests and encoded-frame checks | `films/*.json` and `results/checks/media` |

See [the course and measurement note](METHODS.md) for the definitions, [the design decisions](design/PLAN.md) for scope and [credits](CREDITS.md) for software and asset provenance.

