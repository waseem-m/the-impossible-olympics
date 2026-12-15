# Race a student in Live Arena

The Academy runs paired training and exams on a specific 24 m course. The [live exhibition](https://github.com/waseem-m/the-impossible-olympics/tree/live-mujoco-arena/extras/arena_runtime) uses the same biped in an open-ended race against the clock, with different starts, a longer time input and optional interventions. It is a separate test of how the athlete behaves. It cannot replace the matched exam.

The classroom choice is student **3301** in all seven timetables, selected before the study outcomes were available. The nine ages match the interactive lesson replay. U000 is the random initial actor. U128 is graduation. The names include the arm and seed. Several early entries really do have identical weights because their practice is identical up to that point.

Run these commands from `extras/` with the project environment enabled. Creating an export needs the completed local training folders. Verifying it does not.

```bash
./run -m academy.export results/academy/library --seeds 3301
./run -m academy.export results/academy/library --verify
```

The publication contains only the three linear layers of each Gaussian mean policy. Sampling variance, critic weights, optimizer state and training traces never enter a live decision. Files contain ordinary float32 arrays. Each manifest links the source checkpoint digest, mean parameter digest, number of simulator decisions and archive digest. A fresh export checks architecture, training source hashes, full exposure, timetables and exact action equality on a fixed set of numerical probes before publication.

The optional **graduates** folder adds units 64 and 128 of the other 15 seeds, across all seven coaches. Together with the 63 classroom actors it provides every primary halfway and graduation policy. This lets a reviewer reproduce the whole 96-start final comparison from the repository. To export that selection from the training archive, run `./run -m academy.export results/academy/graduates --seeds $(seq 3302 3316) --units 64 128`. In a combined checkout load it with `./arena_runtime/play --library academy/graduates`. A larger local export with every saved checkpoint includes this group already. Avoid combining the two optional exports with each other.

When the two features are in one checkout, a library under `extras/academy/athletes/` is detected automatically. For a private selection export other seeds, times or arms to an additional directory. The example below includes every recorded time available for the selected schedules. It excludes the classroom entries to avoid name collisions.

```bash
./run -m academy.export results/academy/more --seeds 3301 3302 --arms direct academy --all-marks --omit-public
./arena_runtime/play --library results/academy/more
./run -m academy.bridge academy/athletes --deployed-only
```

For separate checkouts run the cross-check from the live branch's `extras/` using absolute paths to the other branch's `academy/bridge.py` and library. Run `./run /path/to/academy/bridge.py /path/to/library --deployed-only`. Omit the last flag to compare against the full source checkpoints. The script checks the 64-dimensional forward observation at actual simulator states, at either side of the range cutoff and near bin edges. It also checks motor commands against the original actor where available and repeats a mixed-physics hurdle exhibition from reset. Its synthetic sensor cases never contribute to a race.

The Arena always issues the forward command to an Academy entrant. Locomotion, contact and the short-horizon command tests in the Academy report are scored by the original [examiner](exam.py). The Arena's own competition rules apply to live races. The class can ask a new question, for example whether the same graduate copes with an unexpected ice patch, without changing the primary result.
