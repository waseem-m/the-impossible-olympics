# Independent checks of the graduation race

**15 December 2026.** Additional implementation checks specified while the first fits were running. They do not select weights or change the comparison, scoring or decision rule in the [protocol](PROTOCOL.md).

* For each of the 112 graduates and all 96 final starts, take the frozen mean actor and integrate the native body from reset. Compare the terminal measurements with the archived exam. Rebuild the body at every 2 ms pose in a second MuJoCo data object, check foot and bar contacts, compute the trailing surface from the engine's geometry transforms, and repeat the jump test. Catch errors caused by axis orientation or by missing a contact between decisions. Compare every bar, including in failed races. Keep the original scoring in all cases and investigate disagreements. This checks two geometry paths on the same dynamics. A common simulator, controller or jump rule error could still pass.
* Check the primary effects directly from integer final pass counts. Recalculate the two-sided sign randomization probabilities by counting integer sums and recompute the simultaneous Student intervals. Reconstruct the published tables, including the original crossed bootstrap, separately with the locked programs.
* Verify the nine public checkpoints per coach against the 441 classroom tapes. Check policy outputs on the Arena's actual observations, verify the rendered capsule endpoints against MuJoCo and reproduce the live classroom race receipt. No live outcome enters the study tables.

These operations draw no new training experience. Reintegrations of an existing start add no independent evidence to a scientific test.

## Rehearsal with pilot policies

The [pilot validation](evidence/pilot-geometry.csv) compared 1,000,793 poses for all 336 starts at the selected pilot rate. The two geometry paths gave the same outcomes for all 1,008 bar opportunities, including the 277 credited jumps and 19 legal finishes. There were no discrepancies in the checked contact, passage or landing times. Each trace hash includes the length and the original double-precision poses of every trial in key order.

From `extras/`, run `./run -m academy.umpire results/academy/new-pilot-check --pilot` with the earlier local fits and pilot records. With the published actors and measured results use `./run -m academy.umpire results/academy/class-check --published --seeds 3301`. Omit the seed argument to check all graduates. Choose a new output folder for every run. The CSV and the separate disagreement log are retained for review. Exact floating-point reproduction uses the same Python, PyTorch and MuJoCo versions as training.

## Release checks

The [handoff test](test_academy.py) runs a published graduate with and without the training reward on six identical race starts. It also checks the early pilot when its local weights are installed. These paths must agree at every decision. The trainer checks a fall at the end of the control step, up to four physics samples. The examiner retains the trace through the first invalid pose. The test checks the integrated positions through the decision boundary and locates the first invalid 2 ms sample separately. Comparing the complete step against the already cut trace caused an indexing error in the first version of this release test. No simulator or ruling was changed.

The [public verifier](validate.py) independently counts both orders of each head-to-head pairing. It compares ticks only when both qualify, keeps ties separate from two failures and leaves the time gap empty if there are no mutual finishes. It also checks each geometry disagreement column, since opposite errors can cancel in the total number of jumps. The [browser checks](check_book.js) reconstruct the matchups from the embedded ordered finish times. The display cursor never changes a ruling or an observation.

## Full graduation check, 21 December

A second pass with native MuJoCo transforms reproduced all 10,752 graduation races (112 students × 96 starts). Across [29,278,403 poses](evidence/umpire/graduation.csv), 32,256 bar opportunities and 7,376 credited jumps, the two implementations gave [zero disagreements](evidence/umpire/flags.json) on sampled rulings, event timing or terminal measurements. This covers unsuccessful runs too. The official score uses solver contacts and pose checks every 2 ms.

### One borderline finish

Of 296 legal finishes, 295 also showed separation throughout the prescribed linear interpolation of joint coordinates. The other case belongs to Running first, seed 3312, key 330018. At its second bar (13 m, 22 cm), the trailing foot cleared by 0.603 and 0.282 mm at the two neighbouring samples. Halfway between them at 4.785 s the interpolated capsule overlapped the bar by 0.191 mm. This is a geometric sensitivity check. The interpolated pose has no measured contact force. Changing the simulator step size could also change the whole trajectory.

The [bar records](evidence/umpire/interpolation.csv) contain 887 separated passages, one overlap and zero unresolved checks. The minimum discrete gap covers the full trial. The witness tick is a sampled point or a fractional tick found by adaptive subdivision. A negative witness suffices to show overlap and need not be the most negative possible gap. The two adjacent gaps use that same capsule, numbered from zero in [exam order](exam.py). For an integer tick the left endpoint is the witness itself. The [checker](margin_check.py) repeats the sweep from the public policies and recovers each witness distance from a second planar pose formula.

The original result stays 37/1,536 (2.41%). Excluding this finish would give 36/1,536 (2.34%). Running first is a secondary arm. No primary contrast changes.
