# Hurdle clinic · Can the biped chain jumps together?

**Exploratory development pilots, 22 December 2026.** This is acquisition, separate from preserving the ability to stand. No change to the [original seven-coach comparison](../academy/README.md), policies, MuJoCo body or race examiner.

## Why train again?

In the [paired obstacle audit](https://github.com/waseem-m/the-impossible-olympics/blob/memory-coach/extras/memory/BOTTLENECK.md) the original Academy had 725 collisions among 846 first-bar failures. Among 690 legal first jumps another 339 attempts stopped short of crossing bar two without hitting it. Of 596 trials with a secure first jump and a live decision at the second cue, 135 reached 15 m on the regular course, 227 with a visible but intangible hurdle and 281 with empty ground. All 315 remaining failures on empty ground were falls. Hitting a bar, reacting to a cue and carrying an unstable gait into the next approach are separate concerns.

The older [training reward](../academy/environment.py) pays for speed, upward motion and lift before contact. Its passage proxy can pay for moving through a hurdle without a legal landing. A future reward 125 decisions away has direct GAE residual weight about 0.0048 at (0.993, 0.965). The critic can also provide information. Neither a plausible mismatch nor an association between speed and falls establishes a learning cause. Run controlled training interventions.

## Small first screen

Graduate biped means from **Academy 3301 and 3302**, with no selection by success, are available through the public library. Start a fresh critic, optimizer and spread for each arm. Use the original 64 inputs, six motors, version 2 PPO, 16 × 128 samples, gamma 0.993, GAE lambda 0.965, seven epochs, batch size 256, constant rate 0.00006, initial Gaussian standard deviation 0.10 and fixed seeds 620000 + graduate ID. This is a controlled restart, separate from an uninterrupted extension of a training run. Use the same schedule and full-height race for every arm. Compare the following.

| Pilot | Change |
|---|---|
| Practice | More PPO under the original rewards. |
| Clear | An extra 320 cost per first hit and 240 bonus for clean passage meeting the original lift proxy. |
| Settle | A forward-progress bonus for controlled motion for 3 m beyond each obstacle. Emphasize a moderate speed and small tilt and rotation. Pay only for new maximum distance after passage. |
| Both | Clear and Settle together. The four rows above separate their effects and interaction. |
| Wide | Both with spread 0.25 to test greater initial exploration. |
| Credit | Both with gamma 0.997, lambda 0.985. Longer effective horizon, same rollout size. |

Costs and bonuses are in raw units before multiplying by 0.06. Settle uses 285 per new metre times exp(−0.45(v−3)² − 4θ² − 0.04ω²) with the velocity in m/s and orientation in radians. A complete three metres at the target would add 855 raw units. It can pay for recovery even after contact. Progress stops at the far boundary and cannot be earned twice. The weight is an engineering choice for this search. No requested target speed or future signal enters the observation. The examiner still requires passing the whole bar without contact, sustained flight with clearance, landing and stability.

Give each 32 slots (1,048,576 additional actions). Assess all 24 paired starts 421002–421025 at slots 0, 16 and 32. Count every fall, any contact, consecutive legal prefix, upright travel, legal 24 m finishes and speed only on legal finishes. Prefer the largest final legal count, breaking ties by prefix, then fewer falls then the simpler intervention. Examine whether gains come from one parent. Pilot ranks guide further experiments only. Show all attempts. With a floor, revisit exploration, observation and credit before spending heavily on the same recipe. Protect 3305–3316 and new keys for a paired comparison after exploration. Include the extra-practice baseline, a frozen reference and a second source where feasible.

These experiments use [course Gaussian PPO and GAE](../../finals/COURSE.md), reward design and observation engineering. Starting a student with its old actor weights follows the [controlled Academy restarts](../academy/PROTOCOL.md). Credit assignment and the speed bonus are project hypotheses. The auxiliary memory loss belongs to the separate retention investigation.

### Follow-up chosen after the first screen

At the last check Wide, the prespecified winner, managed just 1/48. Both led at the first bar (33/48 vs 17/48 for Practice and 14/48 for Wide) but only four starts kept a legal prefix through bar two and none finished. Combined, the frozen parents had 26 legal first jumps and no legal races. These observations justify checking the stability of the first finding and the budget hypothesis.

Extend **Practice, Both, Wide** to 96 slots on the same two parents. Require exact reproduction of weights at 0, 16 and 32. Add a fourth arm **Gentle**, using Both with spread 0.04 near the original graduation average and rate 0.000022, scaled down with the noise to limit disruption. It tests a small-change restart as a package. Keep the same PPO and new start keys as in the screen. Score also at slots 64 and 96. Use the last slot as the endpoint and compare intermediate scores with it. Repeated prefixes are checks, never extra independent observations. A lone finish or a mid-training spike is insufficient evidence of a solution.
