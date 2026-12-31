# The Impossible Olympics · Robust Reinforcement Learning

> **Historical Tier 1 instructions.** This guide describes an earlier standalone release. In the GitHub checkout see `submission/README.md` for V4.1. The historical `tier1.replicate` source checks below require commit `32df914a4895d6956b8d3333db94634c96ed110e`. Use the pinned archive instructions there before running them.

A policy drives six motors. In running, can it still move effectively when gravity, friction or one leg's drive changes mid-stride? In hurdles, can it clear a new course when heights and gaps vary? We test ordinary PPO, the value of practising against a trained rival, and the value of learning from an earlier self.

The course package contains the paper, runnable code, frozen policies, compact per-start outcomes, scoring checks and the earlier tables needed for the main comparisons. The complete project, film masters and raw working archives are larger. SOURCE.txt identifies the exact repository revision. The instructions below start at the extracted RobustRL directory or the corresponding repository root on Linux.

## Three ways to check the work

### 1. Read and check the data

Start with Report.pdf. Verify the standalone archive with `sha256sum -c --quiet SHA256SUMS`. The old and new Biped exams overlap, so we check that the first release's main scores and learning-curve rows carry over exactly. This first check needs only Python 3.12.

```sh
python3 docs/rl-study/check_standard.py
```

Use a fresh environment. The commands below never install into a global Python. If an extractor dropped executable bits, use `chmod +x extras/run extras/live/run extras/tier1/play` in the extracted copy. Use Python 3.12 and Linux x86-64. A CPU is sufficient. NumPy alone suffices to reproduce the new score tables.

```sh
python3.12 -m venv .venv
export OLYMPICS_PYTHON="$PWD/.venv/bin/python"
"$OLYMPICS_PYTHON" -m pip install numpy==2.3.1
./extras/run -m tier1.tables --check
./extras/run -m tier1.segments --check
```

The tables command reconstructs the results from five frozen score packets. It recomputes matched contrasts, crossed intervals, the Holm correction, legal denominators and exact reassignment using all donor indices. It verifies the associated digests. The segments command checks the before, during and after distances, including the first two seconds after restoration. The reference files use the recorded numerical stack and single-threaded operations. For a different stack write to a fresh directory with `./extras/run -m tier1.tables --out "$(mktemp -d)"` and compare counts and tolerances before interpreting a byte difference.

Open extras/tier1/evidence/tables/scores.csv. Filter by group, arm, panel and block. The row marked all is a summary. Never count it as another seed. For the running result select dynamic and read metres. For hurdles select ordinary and read finishes and n. The time column averages legal finishers in hurdles and elapsed duration in running. Empty cells are inapplicable. The comparison table stores legal-rate contrasts as fractions and distance contrasts in metres. Multiplying a difference of fractions by 100 gives percentage points. The remaining tables show paired changes of verdict, opponent comparisons, legal opportunities and checkpoint selection.

### 2. Run the physical simulation and checks

Install the remaining dependencies. The distribution includes the used sources of Gymnasium and Stable-Baselines3 under extras/vendor with upstream notices. The wrappers configure imports and limit numerical threads. Install SDL2 for a local window. FFmpeg and FFprobe are needed for film exports only.

```sh
"$OLYMPICS_PYTHON" -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
"$OLYMPICS_PYTHON" -m pip install -r extras/requirements.txt
./extras/run -m tier1.replicate
SDL_VIDEODRIVER=dummy SDL_RENDER_DRIVER=software ./extras/live/run -m unittest \
  tier1.test_motion tier1.test_design tier1.test_uncertainty tier1.test_readout tier1.test_studio
./extras/tier1/play --body cat --game schools --event moon_ice --verify
./extras/tier1/play --body biped --game jump --event spacing --verify
./extras/tier1/play --body cat --game teacher --verify
```

The first command with the replicate module verifies the inherited policies, the development selection and the earlier rewind. It does not train. Each verify ticket runs a fresh exhibition, then compares the trajectory to an uninterrupted implementation. A CPU wheel or different library build may change the last bits. The original stack used Python 3.12.15, torch 2.11.0+cu130 on CPU, MuJoCo 3.12.0 and NumPy 2.3.1. Display checks used SDL2 software output. Never disable Python assertions.

For the actual audience application, run `./extras/tier1/play`. Use B to switch body, left/right for the contest, up/down for conditions, T for the training block and N for a fresh start. Vote with 1–3. Space starts, pauses or continues. E, M, I, L and 0 apply Earth, Moon, ice, a weak leg or the scheduled law during an ordinary running race. Opponent races and hurdles keep their registered rules. During a race 1–3 magnify a lane, S toggles quarter speed. On the result screen R replays, the arrow keys seek in replay and Q returns to setup. F toggles full screen. Close from setup with Q. Live keys are outside the research tests.

### 3. Retrain only in a fresh unpacked copy

This optional path is expensive. It repeats the new fits with original seeds from their declared start points. All evidence needed to read the report is already included. It does not recreate prior studies, historical hyperparameter searches, all original parent training or a hidden competition bank. The two hurdle calibration choices and historical Cat teacher search are imported from their locked decisions. The screen and ancestry are verified before fitting. The standalone entry point checks the original and expanded action-choice totals and repeats the bounded rewind in training mode. The archive-only inventory and full historical screen require the original research workspace.

Use a **new** extracted project with at least 45 GiB of free storage including the 40 GiB default reserve and 6 GiB available on the local drive. Keep the local job state and bulk output in this separate copy. A mounted shared target can be configured per extras/STORAGE.md instead. A laptop should be plugged in. Individual tasks are CPU-bound. Limit workers to the hardware actually free. A single worker can take many hours.

```sh
export OLYMPICS_WORKSPACE="$PWD" OLYMPICS_STORAGE=local
export OLYMPICS_PYTHON="$PWD/.venv/bin/python"
./extras/run -m tier1.replicate --state "$PWD/repeat-state" --workers 4 --train
```

Only to recover a stopped repeat, check the local status files and PIDs, then use that same command with `--resume`. A lock prevents two copies of a stage from writing. A worker has at most two attempts. The mandatory selection rules still apply. A software difference can change which parents are eligible. Treat repeated runs with the same seeds as reproducibility checks.

To analyze a **finished** repeat separately, use a fresh destination. The wrappers enter extras before starting Python, so pass absolute output paths.

```sh
out="$PWD/repeat-analysis"
mkdir "$out" "$out/records"
for group in cat-sd1 cat-living biped-living cat-running biped-running
do
  ./extras/run -m tier1.collect "$group" "$out/records"
done
./extras/run -m tier1.tables --source "$out/records" --out "$out/tables"
```

## Code map and provenance

* extras/tier1/PROTOCOL.md, HURDLES.md, KEYS.md and REUSE.md define the scientific rules and their scope. lane.py and obstacles.py implement the sports. train.py, rivals.py and refinement.py fit the policies. sprint.py, examine.py, collect.py, uncertainty.py and verify.py handle evaluation and inference.
* extras/tier1/meet.py feeds real state to the frozen policies. stadium.py and classroom.py handle the display. The rendering code never supplies the physics. Film production is optional. A compact hand-in omits videos, long archives and the complete reading edition. Cross-references to those items in historical documents refer to the full private repository.
* Original score tables, earlier experiment summaries and software notices accompany the code. See METHODOLOGY.md, extras/CREDITS.md, extras/vendor/SOURCES and the paper references. PPO is the core RL method. Additional objectives, scheduling and research extensions are identified explicitly. The authors retain responsibility for the science and for describing their actual individual contributions to the course.
