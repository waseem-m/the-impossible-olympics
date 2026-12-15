# Reproducing the specialist events

Use the **extras** folder as your working directory. These procedures are independent of the original project's evaluation files. The historical development checkpoints under `live` are the starting material. The archive separates the exported classroom roster, the search history, the raw comparison and the movies.

## Just watch or play

Open `START_HERE.html` to watch. All video, JS, fonts and images are local. The separate `height.html` loads prerecorded physical poses. Each example can be replayed with either of the two comparison controls. Open individual H.264/AAC files under `films` if the browser cannot play MP4. Preserve the relative directory structure when copying the folder.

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

```bash
./run -m unittest discover -s tests -v
./run ledger.py
./run compare.py check
./run sweep.py check
./run tools/controls.py
node tools/lab_check.js
node tools/grid_check.js
node tools/program_check.js
./play --event cat --lab 3 --middle-cm 32 --seed 81001 --smoke
./play --event mix --smoke
```

To repeat heavier audits, supply fresh output folders. These commands create no new policies. The rollout audit initializes a disposable copy of each model, collects the first stochastic batch with the recorded seed, compares eight hashes and exits before the first update.

```bash
./run tools/matching.py --out tmp/paired-again
./run tools/resample.py --out tmp/first-again -j 4
./run tools/reference.py tmp/reference-again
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

Use a separate directory. `tools/rebuild.py` defaults to planning only. It resolves all dependencies including starts captured from earlier policies. Passing `--copy` creates a new source tree with the historical base checkpoints and no extension results. The command below first prints the full plan, then builds an isolated copy and prints a plan for the landing continuation. Use a fresh destination on each attempt.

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

## Audit map

| Evidence | Location |
|---|---|
| Experiment decisions in sequence | `design/*.md` |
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

