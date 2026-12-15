# Reproducing The Impossible Olympics

Start with the recorded study. All simulation, training and display scripts run locally. The recordings, policies and checksums are separate from the earlier project stages. No sign-in or network is needed to examine the included results.

## 1. Pick the right package

| Package | What to do after extraction |
|---|---|
| **Classroom** | Open `Olympics/START_HERE.html`. Keep the folders together. Select **Test picture, sound and local films** on the presentation computer. The browser needs local H.264 and AAC playback. The two continuous five-event MP4s work in a normal video player. The first page of `classroom/Presenter.pdf` is a one-page cue sheet. |
| **Research** | Open `Olympics/README.md`. Contains the report, source, raw results, checkpoints, tests, figure files, media checks, Live roster and a Git bundle. The large MP4s are distributed separately. |
| **Source** | A clean tree for re-running experiments. Contains the design decisions, course audit, selected legacy controls and source dependencies. No new trial records or final roster. The HTML player needs the separate films. |

Extract the ZIPs into **separate directories**. Research and Classroom both use the root name `Olympics`. To play the show inside the research copy, copy `Classroom/Olympics/stadium/video` to `Research/Olympics/stadium/video`. Copy `Classroom/Olympics/generated/showreel` to `Research/Olympics/generated/showreel` for the two separate Live films. Here Classroom and Research refer to your two extraction directories. Both packages ship the same Live gallery, figures, fonts, presenter notes, static player data and PDF. You can also use the separate Classroom folder directly. The Source copy is intentionally independent.

If all three archives and the adjacent delivery manifest are present, check the ZIPs with `sha256sum -c SHA256SUMS` in the delivery directory. Inside an extracted package, verify the matching manifest. In Classroom use `sha256sum -c classroom.sha256`. In Source use `sha256sum -c source.sha256`. Use `sha256sum -c generated/validation/*.sha256 design/*selection.sha256` in Research to compare the main estimates, locked selection and tuning records with the original checkpoints for this release. These checks detect changed bytes. They do not authenticate a sender.

## 2. Verify the science without learning or simulator libraries

From the extracted Research folder, use Python 3.12 without optimization. These checks are read-only.

```bash
python3 -B verify.py --files
python3 -B verify.py --original
# If the movies were copied alongside the research data
python3 -B verify.py --videos
```

The local working directory has no ZIP manifest. There use `python3 -B verify.py --videos` or `bash tools/reproduce.sh verify`. The independent checker uses only the standard library. It reconstructs results from exported rows, verifies recorded run and handoff digests, checks the trial selection history, and compares the film frame lists. It cannot regenerate simulator states. The `crossed.py` procedure performs that check when producing the data.

To inspect the history locally, run the following in Research. No remote repository is used.

```bash
git clone source-history.bundle ../Olympics-work
git -C ../Olympics-work log --reverse --oneline
```

The earliest commit freezes the core design. Later declared tests are dated relative to the motivating findings. This is a local history. Neither commit dates nor a checksum constitute external preregistration. The Git tree omits generated weights and results. Use Research to examine them, or a clean clone to recompute them.

## 3. Runtime for simulations and training

Tested on x86-64 Linux with Bash, Python 3.12, local worker processes using `fork` and CPU tensor operations. The exact observed versions are in `generated/runtime.json`. The older `design/runtime.json` predates the additional public Walker2d transfer files. The research runner sets BLAS and Torch work to a single thread per process. A GPU is unnecessary. Directory paths may contain spaces.

Install into a new virtual environment in the chosen checkout. This example uses the PyTorch CPU wheel. The recorded machine ran the CUDA-capable build on the CPU. Different CPU instructions, math libraries, Torch or simulator builds may change long trajectories or training outcomes.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0
.venv/bin/python -m pip install -r requirements.txt
chmod +x run live/play live/run stadium/run
./run tools/packages.py
bash tools/reproduce.sh tests
```

The wrapper searches `OLYMPICS_PYTHON`, then the local and parent `.venv` environments, then `python3`. For another isolated interpreter use an absolute filename in `OLYMPICS_PYTHON`. The supplied Gymnasium and Stable-Baselines3 subsets take precedence via the wrapper. They are sufficient for the tasks here. Versioned upstream blob IDs in `vendor/SOURCES` let the package checker verify 123 files. Do not add arbitrary external weights to the checkout.

The tests run small calibration updates in temporary folders. They include independent likelihood and return calculations, raw and bounded action handling, the bootstrap at the last action, exact training continuation, matched schedules, a swapped-record rejection, score ties, the lead counter, the partner controllers and replay. The read-only checks in §2 require none of these updates.

### Rebuild races without the training implementation

In Research, run `bash tools/reproduce.sh replay` to reproduce the [worked example](DATA.md). For this check only, [tools/replay.py](tools/replay.py) needs NumPy, PyTorch and MuJoCo. It uses the XML file, the raw layers of the frozen actor, the experiment start lists and recorded evidence. It imports no project code. It independently applies the reset distribution, gauge readings, physical changes, clock and bounded mean commands. It compares integration state and action hashes, snapshot arrays and distances, including recovery after restoration.

```bash
bash tools/reproduce.sh replay
# Optional. Reconstruct 26,624 natural races and 55,296 handoffs from reset.
JOBS=4 bash tools/reproduce.sh replay-all
# Separately reconstruct all 2,883 scoring trials across three rewards.
./run tools/replay_rewards.py -j 4
```

The default takes a few seconds here, excluding setup. Full replay can take many minutes. These are strict bitwise checks and may fail with different numerical libraries or CPU architectures. The first command covers one start. The second covers the two studies and the diagnostic with exchanged start sets. The third check interprets the reward trial’s own start schedule and compares signed travel, upside-down credit, contact, effort and the training objective with each record. All three leave the saved data unchanged.

The Linux Live app needs the SDL2 shared library. Read [Live controls](live/README.md). Its default is a 20 s development exhibition. In a non-graphical session, use the following to check all five lengths and the rendering loop.

```bash
bash tools/reproduce.sh live
```

## 4. Recompute saved estimates

Keep the archive unchanged. Work inside the separate Git clone from §2. Copy in the evidence to be analysed. The examples assume the two sibling folders are named `Olympics` and `Olympics-work` and the latter has its own Python setup.

```bash
cd ../Olympics-work
cp -a ../Olympics/evidence .
cp -a ../Olympics/generated .
cp -a ../Olympics/live/roster live/
cp -a ../Olympics/stadium/cache stadium/
cp -a ../Olympics/stadium/measurements.csv stadium/
bash tools/reproduce.sh summarize
```

This mode recomputes the primary scores, four-method comparison, motor replication, cross-evaluation on both sets of starts, paired walker reruns, reward comparison, posture and common-state contrasts, first-update example and training ledger. It rechecks supplemental results against the copied evidence. Recomputing these estimates never trains a policy. The most useful starting points are `generated/tables/paired.csv`, `headline.csv`, `repeat_motor.csv`, `algorithm_summary.csv`, `walker_test.csv`, `reliability.csv`, `walker_forks.csv` and `compute.csv`. The [data guide](DATA.md) explains their units and grouping.

## 5. Rebuild from seeds

Use a **different, clean clone** or a fresh Source extraction. Commands with `race`, `followups`, `walkers`, `endurance` or `fresh` perform substantial new training. The saved Research results remain available regardless of whether you run them. First inspect the hardware and cost ledger in Research. The summed worker hours are wall intervals accumulated across simultaneously running training workers. They exclude separate evaluation, film encoding and packaging.

```bash
# From the root of the clean source checkout, after the installation in §3
JOBS=4 bash tools/reproduce.sh fresh
```

The same study can be run in the following phases. Use either `fresh` or the phase sequence. Inspect [the script](tools/reproduce.sh) for the underlying Python commands. The worker count changes concurrency. The number of simulation lanes remains fixed.

| Phase | Main work |
|---|---|
| `race` | PPO grid and exact continuation, separate four-method search, selection checksums, 8 training trios, 5 comparison seeds, natural races, common-state branches and full handoff replays |
| `followups` | Transfer, spread, frozen-policy gradient variance, physical inputs, frequent one-step updates, PPO settings, wider learning-rate search, 16 new motor pairs, exchanged start sets, posture audit, 8 fresh reward triplets and one historical case |
| `walkers` | Six families of candidate gaits and controls, two screens, 100-start confirmation, immutable selection and 100-start test, then public-task, foot-friction and reliability checks plus eight pairs testing the selected schedule from scratch |
| `endurance` | 20 s cat training for three trios, common checkpoint selection, fresh development races, export, 20–100 s Live checks after walker export |
| `summarize` | Derive tables and independently verify the complete result |

Checkpoint selection belongs to the specified phase. In particular, the eight study trios use their last update. The control recipe in the algorithm comparison has its own validation procedure. In the walker study the selected extension begins at the saved actor, critic and Gaussian scale of its parent. Its 480 additional rounds use a new optimizer. An independent training seed is different from a new pose for that same policy.

For an exact reconstruction the script checks the saved selection hashes before the final trios. If they differ, preserve the new outputs, compare `./run tools/packages.py`, the specific trials, platform and seed files, and report the rerun separately. The analysis of the supplied evidence remains reproducible without matching every floating-point trajectory. Complete stages can be reused in the same working copy. Several training paths deliberately reject partially written runs. Keep the failed directory and restart from an intact stage in a fresh working copy.

### Check one training pair without the restart

The main search trained 256 rounds, saved the optimizer and random streams and then resumed two settings to 512. A separate quality check runs the first tuning pair at the selected setting for 512 uninterrupted rounds. It compares each saved tensor and every column of the training logs except the three timings. These are duplicated runs and stay outside the experimental sample and ledger. Research includes the records in `generated/validation/tuning`, alongside the direct XML replay log in the parent folder.

To repeat this check in a working copy containing the evidence, give it a **new** output path. It trains two learners concurrently. It never updates the archived weights.

```bash
./run tools/check_training.py --output generated/qa/independent-copy
```

## 6. Rebuild the films, classroom and reports

The render needs FFmpeg and ffprobe with libx264 and AAC. The classroom builder uses Node.js 22 with no npm modules for the normal checks. The report builder uses a separate Python environment, a legally installed Arial family, LibreOffice's `soffice` and Poppler. Plotting uses Lato from this project. Use the following in a working copy after §4 or §5. Film files are created only in an empty video destination. If choosing a fresh render after §4, first move the clone's copied `generated/display` aside so the saved exhibition checks stay separate from the fresh ones.

```bash
python3.12 -m venv .paper-env
.paper-env/bin/python -m pip install -r paper/requirements.txt
export PAPER_PYTHON="$PWD/.paper-env/bin/python"
bash tools/reproduce.sh render
bash tools/reproduce.sh gallery
bash tools/reproduce.sh paper
```

If using §4 with the existing films, copy `stadium/video` and `generated/showreel` from Classroom into the same relative paths, then skip `render`. For a report-only rebuild in §4, the copied tables, pictures and notes suffice after copying `stadium/measurements.csv`, the `classroom/SPEAKER.md` file and the filmed `stadium/video/stride.mp4`. An alternate LibreOffice executable can be supplied via the `SOFFICE` environment variable.

The report includes fixed numerical examples and prose about this run. The [value check](tools/report_values.py) compares the original reported precision with the CSVs and the PDF. If a different machine produces different results, write a new interpretation. Keep this report and its numerical checks intact for the original evidence.

The two separate Live films are in `generated/showreel`. They record the 20-second exhibition and biped tests. Each race includes two seconds at the start, a three-second countdown and a three-second result. The recording replaces the controls at the bottom with explanatory captions. Run `./live/run recording.py legs --preview` or `./live/run recording.py cup --preview` to check the layout and finish order against the existing display files without encoding.

The main report and proof are under `generated/proof`. The printed guide appears in `classroom/Presenter.pdf`. The validator checks the Word styles, margins, footnotes, sources, equations, editable charts, embedded workbook values and page sequence. Pagination depends on the font build and renderer. Inspect the actual PDF after any local change. The distributed proof used the installed Arial-compatible face and LibreOfficeDev 26.8. The Word file explicitly requests Arial.

Each regenerated video depends on deterministic inference, genuine MuJoCo steps and the stored show starts. Encode differences across FFmpeg builds are possible. The media checks examine streams, sampled frames and both complete Cup frame sequences. `node tools/chapters.cjs` checks navigation, voting and the teaching interactions with a local DOM fixture. `node tools/playback.cjs` verifies how the separate on-device check handles playback errors and retries with simulated media events. `node tools/guide.cjs` checks the time budget. The optional `node tools/player.cjs --shots` needs Playwright and a local Chromium installation set via `CHROME`. A real playback check on the classroom system remains important.

## 7. Package a verified copy

To reproduce the portable releases with the supplied results, use the Git clone in §4. Verify that it includes the saved records under `generated/validation`, the films and the report proofs from §6. The validation files include one uninterrupted rerun of the tuning pair and two independent replay logs. Their contents are separate from the reported sample. To recreate them on a fresh run from §5, use `./run tools/check_training.py --output generated/validation/tuning` and redirect the successful outputs of `bash tools/reproduce.sh replay-all` and `./run tools/replay_rewards.py` to `generated/validation/xml-replay.log` and `generated/validation/reward-replay.log`. The tuning check trains two additional copies.

After reviewing the proof, put the two report files in the distribution folder. This protects the working tree against further training commands from the shell wrapper. Run the following only in a clean, committed checkout with no earlier release in `delivery`. The packaging tool reads back every included file and verifies the checksums. It never uploads a file. Timestamps, the full Git bundle, processor timings and office document metadata mean the rebuilt archives can have different hashes.

```bash
mkdir report
cp generated/proof/Impossible_Olympics.docx generated/proof/main/Impossible_Olympics.pdf report/
python3 -B tools/release.py --check
python3 -B tools/release.py
(cd delivery && sha256sum -c SHA256SUMS)
```
