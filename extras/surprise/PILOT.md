# Can Switch run without the instruments?

Imagine the screen that shows gravity, traction and motor strength going dark. The weather changes anyway. What can a runner infer from how its body moves after the last few commands?

**Initial result.** The trained biped relied on the readings. In a small experiment it did not reliably teach itself to replace them. A simpler supervisor that told the learner which world it was in during training was competitive. Early falls made some changes much less frequent in the training data than intended.

[Probe registration](PROBE.md) · [Motor-learning registration and equations](PLAN.md) · [Every trial and cost](evidence/pilot) · [Recalculation](check.py)

## First measure the gap

Use the same [published Switch controller](../live/specialists/roster.json), initial physical states and randomized timings. Keep the mechanisms distinct. **Announced** sees two seconds into the schedule. **Present** sees the current physical law without a warning. **Dark** sees neither. It still has its clock and body sensors. The outcome is survival for 20 seconds, and horizontal distance until the actual stop. Every group finished 8/8 on Earth at an average of 62.46 m, with identical command and body traces.

| Existing controller | Moon | Ice | Left drive | Medley | All changed /32 | Mean distance |
|---|---:|---:|---:|---:|---:|---:|
| Announced | 7 | 3 | 4 | 4 | 18 | 39.74 m |
| Present | 7 | 5 | 5 | 5 | 22 | 42.46 m |
| Dark | 3 | 4 | 0 | 0 | 7 | 28.44 m |

The [120 replay records](evidence/probe/runs.csv) verify that Present and Dark are identical until the change. The +14.02 m difference justified a learning pilot. Eight starts per event are too few to rank announcement strategies. We kept the new test separate.

## What was learned?

Each student starts as Dark. The old policy can propose four motor responses to the same measured pose. The new network can blend or subtract them using the last 128 ms of its own motion. The correct law is hidden at deployment. The privileged version of the **same runner** supplies target motor distributions only during practice. Label directly supervises the three blending coefficients with the true law during practice. Its extra signal is simulator supervision, distinct from self-distillation.

On eight **new** starts per event, each trained condition pools two practice seeds. The two frozen references are evaluated just once. Recovery is the distance in the first two seconds after restoration, including zero for earlier falls. Medley restores Earth at the final change.

| Condition | Changed finishes | Mean distance | Recovery | Earth finishes |
|---|---:|---:|---:|---:|
| Dark | 9/32 | 32.53 m | 1.33 m | 8/8 |
| Present | 19/32 | 39.07 m | 3.10 m | 8/8 |
| PPO | 15/64 | 30.04 m | 1.24 m | 16/16 |
| Coach · PPO plus self KL | 18/64 | 31.56 m | 1.52 m | 16/16 |
| Copy · self KL alone | 19/64 | 30.38 m | 1.49 m | 16/16 |
| Label · PPO with law feedback | 28/64 | 35.39 m | 2.29 m | 16/16 |

Coach gained +0.86 m and +2.17 m over PPO by practice seed. Its average fell 0.97 m short of Dark. Copy gained +0.95 m and lost 0.28 m. **Neither passed the [expansion rule](evidence/pilot/decision.json).** Label's advantage over PPO was +5.35 m and over Dark +2.86 m. Gains for a label head do not establish self-distillation. [Per-event scores](evidence/pilot/summary.csv) include unfavorable changes.

## Why the next question concerns exposure

A third of the planned changed events concerned motor weakness. Only 2.3–2.7% of actual decisions per arm reached that law. Early falls remove practice precisely where it might matter most. Earth occupied 68–71%. Every trained arm failed all 16 weak-drive attempts. Even Present scored 0/8 on those starts after 5/8 in the probe. The instructor also has limitations. Uneven exposure is a candidate explanation, and this observation alone cannot identify the cause. The medley had no direct student practice, though Switch had seen medleys before.

The study spent 524,288 motor decisions on training, 695,357 on the separate pilot assessment and 228,121 in the probe. [Costs](evidence/pilot/cost.csv) include 12,288 actor updates plus paired critic updates. The eight fits used 229 worker CPU seconds including 96 on optimization. Pilot evaluation used 297 more. The probe took 72. The 19,857,408-decision inherited career is shared. A training seed changes the new learner's practice, never the history of the original teacher.

From `extras/` use `./run -m unittest discover -s surprise -t .` and `./run -m surprise.check`. Reproduction from scratch in a clean output namespace uses `./run -m surprise.course results/surprise/information` and `./run -m surprise.pilot --workers 2`. Use the same Torch and MuJoCo versions as the [receipt](evidence/probe/receipt.json). The compact checks use the released summaries and hashed trial records without refitting.
