# Independent checks of the graduation race

**15 December 2026.** Additional implementation checks specified while the first fits were running. They do not select weights or change the comparison, scoring or decision rule in the [protocol](PROTOCOL.md).

* For each of the 112 graduates and all 96 final starts, take the frozen mean actor and integrate the native body from reset. Compare the terminal measurements with the archived exam. Rebuild the body at every 2 ms pose in a second MuJoCo data object, check foot and bar contacts, compute the trailing surface from the engine's geometry transforms, and repeat the jump test. Catch errors caused by axis orientation or by missing a contact between decisions. Compare every bar, including in failed races. Keep the original scoring in all cases and investigate disagreements. This checks two geometry paths on the same dynamics. A common simulator, controller or jump rule error could still pass.
* Check the primary effects directly from integer final pass counts. Recalculate the two-sided sign randomization probabilities by counting integer sums and recompute the simultaneous Student intervals. Reconstruct the published tables, including the original crossed bootstrap, separately with the locked programs.
* Verify the nine public checkpoints per coach against the 441 classroom tapes. Check policy outputs on the Arena's actual observations, verify the rendered capsule endpoints against MuJoCo and reproduce the live classroom race receipt. No live outcome enters the study tables.

These operations draw no new training experience. Reintegrations of an existing start add no independent evidence to a scientific test.
