# Biped training extensions and frozen failure diagnostics

[Approved continuation](tier1-training-improvements.md#approved-continuation-after-prs-2831) · [Literature-driven reassessment](athlete-improvement-reassessment.md) · [Fixed-checkpoint comparisons and measured cost](extension-evidence/TABLES.md)

This is a development follow-up to the locked Tier 1 release. We extended the exact matched studies far enough to separate short-run regressions from effects at longer budgets. We also replayed frozen athletes from identical simulator states to identify actionable control failures.

## Earth · finishing and running speed

**Native exploration preserved Leap's gait at 900k.** Both seeds finished 12/12. The existing σ=.30 controls each finished 0/12. Distance for the two native-noise runners was 76.22 m and 69.67 m, compared with 73.15 m for frozen Leap. The changes were +4.2% and −4.8%. Both seeds met the original final retention tolerance after extension. The frozen parent remains the Earth reference for the warm-start comparison. These deterministic scores measure the effects of the initial noise treatment during training. The experiment covers two new fine-tunes from one frozen parent and does not estimate stochastic deployment reliability.

**The higher discount improved final survival, with one seed learning a full-race gait.** At 3M decisions, γ=.998 finished 0/12 and 12/12, versus 0/12 in both γ=.990 seeds. Mean time before fall increased by 2.66 s and 14.67 s, meeting the original numerical screen through survival time in both paired seeds. The full-race gait averaged 37.40 m, about half frozen Leap's distance. The lower-discount seed that finished 9/12 at 2.25M lost all finishes by 3M. Across the fixed learning curve, the average normalized area for finish rate was 11.3% at γ=.990 and 7.3% at γ=.998. The endpoint benefit and the earlier checkpoint advantage answer different questions. The results support longer-run sensitivity to discounting and checkpoint age. They give limited evidence about the reliability of either learning recipe across training seeds.

The larger Experiment A runs isolate γ at λ=.95. They compare fresh Tier 1 Earth training at .990 and .998, with two matched original seeds and identical reward, actuator scale, clock and 20-second fall judge. The two λ=.995 arms remain part of the original [900k factorial](tier1-initial-tranche.md). The longer experiment addresses γ on its own. Its matched finish and early-fall outcomes are in the [learning table](extension-evidence/a-learning.csv). Frozen references set a higher performance bar on these starts. Wide finished 12/12 at 77.14 m, Tempo finished 11/12 at 78.04 m, and the long specialist `length/usual0/4096` finished 11/12 at 84.62 m. These are athlete comparisons across different training histories.

![Earth finish rates and distances by training age with individual seed traces and the frozen Leap reference](extension-evidence/earth-learning.png)

The trainer used the same critic initialization, Adam settings and seed schedules as the historical pilots. All four Experiment A jobs replay the 675k–900k interval before extending. Each Leap job replays 225k–450k using the archived trainable native per-joint log scale and its optimizer state. The parity tests compare policy and optimizer tensors, RNG states and reset/law exposure digests. Exact training replay consumes explicit, separately reported commands. The archived development panels remain fixed across all Earth comparisons.

## Hurdles · legal reliability over the original schedule

**The full budget erased the early pooled deficit while leaving no reliable Wide advantage.** Both arms finished 82/144. Wide lost 6 and 7 finishes in the first two paired seeds and gained 13 in the third. Its spacing-only score rose to 25/36 versus 18/36 for WideShort. The ordinary and height-only panels favored WideShort, and the combined panel was 24/36 versus 22/36. Wide recorded 42 collision failures versus 23 for WideShort. WideShort recorded more other falls, 37 versus 16. The variation across time, shifts, and seeds gives a stronger explanation than a universal recommendation for either trace length. WideShort won 71 paired races versus 39 for Wide and was 0.46 s faster on average in the 54 paired races both finished. Its curve area was 55.5% versus 44.3% for Wide. The archived Wide checkpoint finished 47/48 here, ahead of every new mandatory endpoint. The new contrast misses the original advancement screen at 1,536 as well as at 384.

At 384 updates, the [historical short replication](biped-hurdle-gae.md) finished 60/144 with λ=.995 and 83/144 with λ=.950. The completed study reruns all six continuations with their original seeds, actor/critic initialization, Adam and the original 1,536-update learning-rate schedule. Each run adds 6,291,456 decisions to the same 7,077,888-decision original specialist history. The λ contrast shares a parent. Three continuation seeds measure sensitivity to fresh continuation randomness within that lineage.

The 384-update checkpoints matched the old policy tensors and the original first-rollout fingerprint. All 384 training log rows matched per run after excluding elapsed time, and the 288 update-384 development race records matched the original receipts exactly. All ages use the same four equally weighted course panels and exact physical fingerprints. Legal completion requires solid-bar clearance, a scored flight and a stable landing. Head-to-head scoring keeps nonfinishers and tied finish ticks. Finish times are paired only when both athletes finish legally. The later endpoint uses the original numerical screen for interpretation. The 384-update decision remains on record.

![Full-budget hurdle finishing and final paired panel effects](extension-evidence/biped-gae/learning-curves.png)

## Frozen diagnostics · where control and legality break down

Switch ran an identical Earth prefix before each registered intervention. At onset we replayed Switch, Flux, and Leap from the same integration state under Earth and the changed law. Each retained its native sensor, with advance warning disabled. Bitwise restored versus direct donor-to-recipient replay checks included native inputs, policy commands, integration states and each segment's end distance. The unchanged Switch branch also matched the official Earth judge on the check starts. The experiment tests what a recipient can do from **Switch's** states. General transfer from other donor states and an action-level optimum remain open.

The diagnostic stage used four calibration starts per law to choose one fixed alternative, then eight separate diagnostic starts. Calibration picked Flux for all three laws. All eight Switch prefixes reached onset for each law.

| Intervention | Full races Switch / Flux | First 2 s, Switch / Flux | Two seconds after restoration, Switch / Flux | Diagnosis |
| --- | ---: | ---: | ---: | --- |
| Moon, 25% gravity | 7/8 · 8/8 | 6.47 · 6.57 m | 4.49 · 5.09 m | One rescue and no harm. Both reach 8/8 in the matched Earth control. |
| Ice, 5% friction | 6/8 · 5/8 | 5.01 · 5.56 m | 3.83 · 3.45 m | Flux gains 11.1% in initial progress, rescues one fall and causes two additional falls. |
| Leg, 35% left drive | 5/8 · 0/8 | 3.11 · 1.73 m | 2.62 · 0.00 m | Frozen handoff is harmful. Candidate-set hindsight adds initial progress without an extra finish. |

Progress stops accumulating at the official fall. The restoration window is `x(b+2)−x(b)` with terminal displacement held fixed. The candidate-set hindsight finishes were 8/8 Moon, 7/8 Ice and 5/8 Leg. Switch and Flux finished all 8 matched Earth controls. Leap completed 6/8 after an Earth handoff and 0/8 after each single-law change. The Moon result clears the **descriptive** 10-point pilot bar through one paired rescue. The Ice result clears the initial-progress bar and loses a legal full-race finish. Flux gains 0.28 m in its first two seconds after the same Earth handoff. The changed-law progress gain is 0.11 m on Moon and 0.56 m on Ice. The one Moon rescue and the Ice pace gain motivate distinct control questions. A small, guarded Moon correction can target survival, and an Ice test can target whether initial pace persists through restoration. They favor keeping Switch for the leg disturbance. One rescue from eight starts leaves substantial uncertainty and gives no evidence that a residual policy will learn the correction.

The replay records per-joint saturation, delivered commands, actuator force, solver foot load and support. These are sampled at command boundaries. The recorded first-switch state, clock, physics fingerprint, tape, native inputs and branch trajectory digests support independent verification. Mean actuator force combines six joints in the compact diagnostics table. The joint vectors distinguish commanded effort, scaled delivery and resulting actuator force. Mechanical power was not estimated.

For hurdles, frozen Spring finished 8/8 on ordinary, 7/8 on higher, 5/8 on shifted spacing and 4/8 on the combined panel. Frozen Wide finished 8/8 on each. This small, paired panel characterizes the selected policies on new reset keys. Spring encountered seven first-failed-bar contacts. Six occurred before a judge-defined crossing flight or on attempts with no qualifying crossing flight, and one was during a detected flight. One other trial failed before complete passage. These data point first to approach and passage timing for Spring under spacing shifts. Both snapshots retained their native observation schemas.

No first-failure attempt earned either of the reconstructed passage or delayed-upright credits without passing the corresponding independent jump check in this sample. The diagnostic reconstructs those two reward terms from the native rear-edge sensor, solver-contact records and command-boundary poses on the common judge's trajectory. Other shaping terms and native training-course rollout incentives remain unmeasured. This supports measuring the complete proxy-to-judge relationship on weaker candidates before changing the reward.

[Running by law and controller](extension-evidence/running-diagnostics.csv) · [Paired running rows](extension-evidence/running-diagnostics-paired.csv) · [Hurdle failure stages](extension-evidence/hurdle-diagnostics.csv) · [Per-bar receipts reduced to tabular form](extension-evidence/hurdle-diagnostics-bars.csv)

## Provenance and reproduction

Use the existing project Python environment with the configured shared archive mount. Execution revisions are recorded per workload. New large artifacts are isolated under `athlete-budget-extensions/extras/results/artifacts/` on shared storage. The four subdirectories are `full-biped-gae-v1`, `earth-extension-leap-v1`, `earth-extension-a-v1`, and `frozen-athlete-diagnostics-v1`.

The archive includes native checkpoint checksums, exact settings, replay receipts, interim/final policies and training timing. The training tranche executed 48,398,736 commands, including 10,787,184 commands to reproduce earlier training. B took 46.0 minutes to fit and about 2.0 minutes to score. A took 29.3 minutes including scoring, and Leap took 5.9 minutes including scoring. They overlapped on CPU. B throughput increased from about 12k commands/s across six workers during the first 384 updates to about 16k/s in its final block after the independent jobs cleared. This was recorded during the live workload, so the rates include thermal and scheduling effects. A and Leap use the validated window-boundary resume format with Adam, policy/critic tensors, PyTorch and NumPy RNG and exposure counters. New B recovery packets retain serialized MuJoCo/Gym lanes, model and optimizer, RNG states, collector timing, and the most recent observations and episode flags. MuJoCo lane serialization was exercised in a next-command parity probe. Full PPO restart from a B recovery packet is a separate, untested capability. Load serialized simulator objects only from this trusted local archive.

Regenerate the compact evidence without training or simulating. Provide an unused absolute output directory. The chart and table code also accepts a mounted `--source` for the four artifact roots.

```sh
export OLYMPICS_PYTHON=/path/to/project/environment/bin/python
./extras/run -m tier1_improvement.extension_report /path/to/new/evidence
./extras/run -m tier1_improvement.extension_tables /path/to/new/evidence
```

All ten existing motion and native-reader tests passed. The historical 384-update report summary reproduced byte-for-byte through the extended reducer. The work ends here for review. The next choices belong to the integrated [roadmap](../../ROADMAP.md#tier-1-follow-up-studies).
