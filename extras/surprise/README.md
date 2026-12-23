# The Blind Medley

**Would you take away the physics gauge to make the race more interesting?** Show the [37-second film](films/The_Blind_Medley.mp4), pause before the start, and let the class choose a lane. All three are versions of one biped. They begin in the same pose. Nobody gets advance notice.

* Orange **Dark** runs the original Switch with its physics gauge disconnected.
* Purple **Student** learned from a frozen copy of itself with the gauge on. Only body motion, the race clock and its recent commands are available to the learner in the race.
* Cyan **Informed** is that original teacher with just the current readings.

The student outlasts both on the preassigned start. The question for the class is whether that makes it the best racer. The last two screens disclose all 32 medley comparisons against matched PPO and the four changed-event averages. Keep those screens in the presentation.

## Result in one minute

On the fresh panel, adding a motor imitation loss to PPO produced **17/32 medley survivals versus 0/32** with PPO alone. The average medley distance also rose from 26.48 to 32.21 m. This held up in direction in both practice seeds. The parent had seen medleys earlier in its career. The new learner had never practised switching directly from Moon to ice.

Across all four changed events, the student stayed up more often but travelled **1.10 m less** on average than PPO. It also sacrificed **10.33 m on Earth** relative to the original. Neither self-distillation arm met the [registered advancement rule](BALANCE.md). We closed the investigation at the second pilot. This is development evidence from **two practice seeds and one original career**.

[Why this was a gap](PROBE.md) · [Student and controls](PLAN.md) · [First attempt](PILOT.md) · [Exposure repair](BALANCE.md) · [Individual scores](evidence/rotation/summary.csv) · [Decision record](evidence/rotation/decision.json)

## What this tests

The earlier warning experiment changed information during PPO. Our counterfactual work taught an opponent or a selector. Here the runner's **six motor commands** change. Its teacher is the same historical motor policy with privileged access to the true current law on the student's own states. This is self-distillation with a training-time information advantage. No rival or external expert picks a move.

Every trainable arm starts at Dark. At each decision it asks the original controller for its four responses to the same body under all four possible laws. A small network looks back 128 milliseconds and adjusts the relative contributions to one Gaussian motor policy. No input selects the real law. Computing all four responses is a deployment cost. This design protects the old motor network and limits what can be learned. It tests learning a new way of using existing motor skills. It cannot establish that an athlete invented a new gait from scratch.

* **PPO** learns from the native locomotion reward only. **Coach** adds forward Gaussian KL to the privileged original's commands. **Copy** uses the same KL alone. **Label** receives PPO and direct supervision of the law coefficients. Label is a positive control for privileged information. The original race rewards and optimizer opportunities remain common. Loss scales were fixed in advance and each method had one setting.
* An initial sensor-removal probe found 22/32 changed survivals with live readings versus 7/32 without. In the [first pilot](PILOT.md), only 2–3% of actual training decisions encountered weak motors. The repaired practice schedule assigns two out of eight lanes to each law **on every motor tick**, even across falls. It changes reset laws and the sequence distribution along with exposure. Motion, experience after falling and physical states can still differ.
* All reporting below uses the mandatory last policy. Apply unannounced quarter gravity, 5% friction, 35% left-leg drive or Earth → Moon → ice → Earth. Score actual displacement through the end or a fall. Survival means reaching 20 seconds without falling. These are flat time trials. Legal hurdle finishes and championship points do not enter the score. Frozen references have one deployment per key, so use rates when comparing rows.

## What worked, and where?

Each cell is **mean metres · survivors**. There are 16 starts per event for each frozen reference and 32 per trainable arm. The final column pools four equally weighted events, excluding Earth. No starts were substituted.

| Policy | Earth | Moon | Ice | Weak leg | Medley | Changed |
|---|---:|---:|---:|---:|---:|---:|
| Dark | 62.25 · 16 | 42.88 · 10 | 41.64 · 9 | 14.81 · 0 | 26.57 · 0 | 31.47 · 19/64 |
| Informed | 62.25 · 16 | 51.36 · 14 | 46.16 · 13 | 27.14 · 5 | 41.73 · 11 | 41.60 · 43/64 |
| PPO | 61.34 · 32 | 41.61 · 21 | 38.08 · 14 | 14.67 · 0 | 26.48 · 0 | 30.21 · 35/128 |
| Coach | 51.92 · 32 | 38.47 · 23 | 33.81 · 19 | 11.98 · 0 | 32.21 · 17 | 29.11 · 59/128 |
| Copy | 52.62 · 27 | 43.70 · 24 | 38.49 · 18 | 14.91 · 1 | 30.88 · 6 | 31.99 · 49/128 |
| Label | 56.06 · 32 | 40.61 · 21 | 29.35 · 12 | 12.77 · 0 | 32.25 · 13 | 28.75 · 46/128 |

| Paired evidence | Practice 9511 | Practice 9512 |
|---|---:|---:|
| Changed distance, Coach minus PPO | −2.194 m | −0.005 m |
| Changed distance, Copy minus PPO | +4.196 m | −0.637 m |
| Changed survival, Coach versus PPO | 25 vs 20 of 64 | 34 vs 15 of 64 |
| Medley survival, Coach versus PPO | 8 vs 0 of 16 | 9 vs 0 of 16 |
| Medley metres, Coach versus PPO | 32.77 vs 27.14 | 31.64 vs 25.83 |

**Acquisition and improvement.** On the five medley keys where both frozen versions fell, Coach survived on four distinct keys at least once, six passes in ten paired opportunities. The runner can produce outcomes absent from both reference versions on particular starts. It still fell short of the informed runner's overall medley rate and distance. Copy's +1.78 m pooled improvement over PPO reversed sign across seeds. Only one out of 128 trained weak-leg trials survived. Equalizing experience alone did not solve that event.

**Retention and combination.** Coach kept all 32 Earth survival checks but lost speed. It helped combine Moon and ice more reliably at this budget. Label alone with PPO also reached 13/32 medleys and 32.25 m. The observed combination benefit is compatible with an effect of privileged supervision more generally. Frozen motor features, exposure to individual laws and the teacher's previous medley practice are shared advantages. This design has no separate test of forgetting previously learned unconditional specialists.

**When did it help?** On the four changed events both Coach and PPO reached the change on every trial, and both still had 91/128 standing two seconds later. By restoration they had 61 and 41. Two seconds after restoration they had 59 and 35. Mean displacement in those two seconds, measured from restoration, was 2.14 vs 1.29 m. This includes zeros after early falls. Coach gained 36 finishes and lost 12 against PPO on matched starts. It had already travelled only 5.13 m versus 6.35 m in the two seconds **before** the change. A more cautious approach could help. Identical resets do not separate that mechanism from feedback after onset. [All paired gains, losses and timing contrasts](evidence/rotation/contrasts.csv) are descriptive.

**Did changing practice help?** Reusing the original eight keys at equal age, 65,536 decisions, the rotation schedule changed mean distance by +1.72 m (PPO), −1.18 (Coach), +2.27 (Copy), −4.17 (Label). At twice that budget the differences from the original pilot were +2.38, −2.06, +2.10 and −7.66 m respectively. These [repeated evaluations](evidence/rotation/paired_deltas.csv) compare practice packages. Only the final round faced the new 16-key panel.

**Next scientific test.** With a new registration, vary the learner's speed before onset and switch policies from the same body and recent history. Contrast privileged imitation, privileged labels and a deliberately slow PPO control. Use multiple independent parents, a fresh mixed-law panel and separate speed and survival endpoints. This would address latent preparation and lineage dependence. No additional training is scheduled from these pilot outcomes.

## Costs and verification

Both stages inherit the same [19,857,408-decision Switch](PLAN.md). The first stage added 524,288 decisions. The second added 1,048,576 (262,144 per law), 24,576 actor steps and as many critic steps. Its [eight fits](evidence/rotation/cost.csv) took 510 summed CPU seconds including 215 on optimization. The two old-key passes used 1,132,643 evaluation commands and 565 CPU seconds. The fresh comparison used 1,412,139 and 623. Evaluation and practice costs are separate. Neither a second practice seed nor a new observation key makes another Switch ancestor. See [methods and attribution](PLAN.md#method-boundary) for the course boundary.

Run from `extras` in the pinned project environment. These commands audit the evidence, exercise deterministic engineering tests and verify the film. They never refit a student.

```sh
./run -m unittest discover -s surprise -t .
./run -m surprise.check
./run -m surprise.balanced_check
./run -m surprise.outcomes
./live/run -m surprise.film ../surprise/films --verify
```

To render a fresh 1080p50 film with the CPU writer, use `./live/run -m surprise.film ../results/surprise/new-movie` with an unused destination. The screening edition is 720p50. The recorded master and copy used NVIDIA's encoder with the [optional production helpers](https://github.com/waseem-m/the-impossible-olympics/blob/4d40da1/extras/rival/production.py). Pixel encoding can differ. The motor commands, state sequences and results must agree. Key 9503000 and student 9511 were fixed before the second pilot. Each lane runs independently. The renderer taps the 2 ms poses, shows changes on the first 50 Hz frame at or after the switch, freezes terminal poses and checks every lane against its action and state digest.

For a new research replication use a separate clean checkout and unused result directories with [storage configured](../STORAGE.md). Follow the first pilot's instructions, then run `./run -m surprise.rotation --workers 2`. The simulators and policy updates used single-thread CPU workers. The lab launcher also yielded to prior experiments. The export options for the checkers require an empty destination for their new records. Keep the committed evidence intact. The optional `--release` for the film extracts the reserved student only once. The [adapter](evidence/example/weight.json) is stored without its optimizer.
