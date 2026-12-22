# Did the rival explore enough?

**It learned useful timing with very incomplete feedback.** On 256 Relay practice starts, the faster-learning state policy reduced deterministic distance from 46.36 to 38.25 m in its first 20 PPO updates. Another 60 updates brought it to 37.46 m. The clock-only counterpart finished at 46.00 m. These practice starts chose the rate. The [separate challenge](PROTOCOL.md) tests whether the effect survives new resets.

The training table held 768 starts × 21 possible announcement times, or **16,128** simulated outcomes. A wait gives the next observation and zero reward, followed at termination by a single score. Some outcomes are masked by a fall. Counting a deadline entry when the runner has already fallen measures what the learner was given, even if announcing at that time could no longer affect the race.

| Inputs | Rate | Races completed | Distinct outcomes | Coverage | Tournament distance | Sampled distance | Final entropy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Runner + time | 0.001 | 9,992 | 2,429 | 15.06% | 37.46 m | 37.76 m | 0.293 |
| Runner + time | 0.0003 | 9,411 | 2,602 | 16.13% | 38.15 m | 38.56 m | 0.460 |
| Time only | 0.001 | 8,950 | 2,166 | 13.43% | 46.00 m | 46.05 m | 0.323 |
| Time only | 0.0003 | 8,720 | 1,906 | 11.82% | 46.31 m | 46.30 m | 0.202 |

Means over twelve seeds per row, at update 80. A distinct outcome is a particular start and time returned at least once during a fit. All 48 fits get exactly 163,840 decision steps each. Earlier commitments yield more completed races at the same step budget. A second visit can still be useful to an on-policy optimizer. Coverage counts do not measure the quality of an update.

## Two ways to race

* **Tournament.** Announce when the announce logit first beats the wait logit. Equality means wait. Some seeds never change their preferred time on these starts.
* **Sampled.** Retain PPO's two action probabilities and integrate exactly over all possible first announcements for each start. Put any probability left after a fall or the last choice on the deadline. This is the distribution used to measure uncertainty. Its entropy is averaged over starts in nats. The original PPO entropy term concerns the two actions at the current decision.

At initialization the runner-aware policy had a mean entropy of 2.684 nats over announcements. Its probability mass on the deadline averaged 29.0%. At rate 0.001 after training the corresponding numbers were 0.293 and 14.1%. The clock-only policy at the lower rate put 88.0% of its mass there. Low entropy can reflect commitment to a good answer or a missed opportunity. The lower state-aware rate explored more of the table yet delivered a weaker mean attack. These data cannot identify an optimal entropy coefficient.

This distinction matters in the [feedback comparison](https://github.com/waseem-m/the-impossible-olympics/tree/alternative-decisions/extras/choices). Showing a student all 21 outcomes offers information that PPO has never received on most training starts. An improvement over ordinary PPO alone would not distinguish a good self-teaching rule from access to more counterfactual results. The direct full-information optimizer provides that control.

## How to verify the curves

The original [48 fits](evidence/training.csv) used 7,864,320 decisions and 444,865 terminal outcomes, plus the original cost of generating simulator tables. They report 2,937.27 seconds summed over simultaneous fits. The [retrospective reconstruction](AUDIT.md) used another 7,864,320 decision lookups and identical PPO updates, taking 1,288.4 CPU seconds across fits and 3,515.8 elapsed seconds under concurrent load. It required no additional physics. No reconstructed actor entered the comparison.

From `extras/`, run `./run -m rival.trajectory`. The [816 recorded points](evidence/exploration/curves.csv) are based on every fifth update from zero to 80. The [fit ledger](evidence/exploration/overhead.csv) and [visit counts](evidence/exploration/visits.npz) cover every original seed, including both rates. To repeat training on the compact numerical archive, use `./run -m rival.trajectory --run results/rival/new-traces --workers 2`. The run checks the archived policy tensors at both ends and the recorded training path at all 3,840 PPO updates. Pick an unused output directory.
