# Development log and exclusions

The learning ledger includes every initialized practice run, even if the later athlete was weak. The jobs, individual policies, technical checks and presentation trials are different records. The following failures are useful when reproducing the development history.

| Attempt | What happened | Resolution |
|---|---|---|
| `logs/setup-error-economy.log` | A Python indentation error stopped a batch at import. | Fixed before PPO began. The successfully initialized jobs supply their full records. |
| `logs/full-step.log` | A first-biped-jump diagnostic could not write a NumPy integer as JSON. | The exported examples use native values. The physics inspection and uncut tape check are independent of the JSON conversion. |
| `logs/test-training-v6.log`, `logs/test-training-v9.log` | Test expectations failed for the whole-course bonus and the one-bar practice cutoff during development. | Retest both cases including premature termination and the full race rule in `tests/test_training.py`. |
| `results/checks/rehearsal1`, `logs/rehearsal-1.log` | An attempted dry run of the analysis preceded a required comparison checkpoint. | No comparison IDs were used. Repeat under a fresh rehearsal name when the training jobs finish. |
| `results/selection/walk9`, `logs/walk9-select.log` | An exploratory screen found the wrong input size for an older actor, 179 recorded inputs versus 203 in a newer construction. | Keep the order in which features were introduced. Reproduce each stored first training batch, including both older controllers. The complete new screen uses the same plan under `walk9b`. See `results/checks/layout` and `test_motion_product_layouts`. |
| `logs/feet1.log` | A separate diagnostic inverted a NumPy batch and foot axis. | Confirm the array has one row per tick before looking up the two feet. The new inspection is in `results/selection/feet2`. |
| `logs/phys17-select.log` | The planned screen started seconds before the last needed checkpoint. Inventory stopped before any simulation or output folder. | Reran the identical plan once the checkpoint was written. See `logs/phys17-after.log`. |
| `results/checks/half_metre_first` | The original film briefly returned to the sensor panel after impact. | Kept the first cut. Held the peak comparison through landing and verified identical frame indices, trajectories and sounds in the released film. |
| Shell return codes | Several long-running parent shells were released while their worker groups continued normally. | Check individual result hashes, completed counts and end records. No incomplete trial is counted as finished. |
| Local HTML window | Desktop/browser hosting was unavailable in the development environment. | Run numerical replay tests, exercise the actual JS controls with local data, inspect exported SVG views and encoded video frames, and run SDL without a physical display. A real classroom browser and audio chain still need a venue check. |

Short practice screens can stop partway through a race. Their purpose is diagnosis and selection. The complete paired comparison uses dedicated starts and a lock. Choices made on development sets can overfit even when new starts change. The new starts do not create independent training runs.


* Cadence preflight `logs/cadence-tests.log` caught the simultaneous presence of two different approach terms inherited from a candidate Steady recipe. This runner had already learned the 6.4 m preview. Before any Cadence practice we removed the older reward and used a Fast parent with no previous range preview for all six continuations. See `design/CADENCE.md`. The Steady policies themselves are unchanged.
* The first warning replay export in `logs/notice-preview.log` stopped while encoding the count of loaded leg changes. Casting that count to a native integer left the 28 simulations unchanged. The new recording and offline checks cover all four conditions at each of the three schedules.
* The independent geometric audit now ends the peak measurement at the first dip below 1.5 cm, even if another lift occurs before landing. The judge has always used this continuous airborne interval. The added synthetic test catches counting a later bounce.

* The continuous replay preflight (`logs/courses-preview.log`) rejected a constant-reading replay with an order-training configuration. A training-only range restriction was being reused for the assessment despite the training restriction being incompatible with the shuffled group. The resulting run stopped before the measurement. Now `measure.spec` sets only an inference-time constant. `Run.reset` refuses it for training. The 26 cm override agrees with the earlier evaluation on compatible designs. `tests/test_recorder.py` checks the three constants on seven real bars against the original single-obstacle override. This check uses an independent reset per height. All 96 preview races completed in `logs/courses-second.log`. Training settings and weights are unchanged.

