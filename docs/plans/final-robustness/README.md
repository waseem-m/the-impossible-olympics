# Where the stride breaks

This development study asks whether the fastest Biped hurdlers can retain speed while learning to handle unfamiliar gaps. It builds on the fixed-distance and distillation work through PR #38. The locked Tier 1 evidence and earlier rankings remain available under their original protocols.

## What the first replays establish

The historical hurdle adapter advanced the simulator without advancing the Academy obstacle pointer. Clinic also reads a separate specialist sensor, which could advance on its own. The correction follows the native examination's 8 ms handoff when the rearmost body surface clears the bar by 55 mm. It is opt-in in both the historical audit and fixed-distance evaluator. Existing Academy reward-based training and generic Academy scoring already advance the pointer. No training histories were rewritten.

In 24 matched development attempts per length (4 nominal, 12 ordinary, 8 hard), the Academy ramp checkpoint changed from **0 to 14** short finishes and **0 to 1** long finish. The Clinic preview checkpoint changed from **3 to 15** and **1 to 9** respectively. Clinic original actually lost its only long finish. These checks establish sensitivity to the observation interface. The script compares full observations and actions, the first six transitions and the final mask against native readers. It also compares untouched specialist traces.

## Controlled diagnostic

The middle hurdle moves around 13 m while the outer two remain at 6 and 20 m. Positive shifts give a longer first gap. Twenty-four initial states cover all six height orders equally. Each athlete sees every offset from exactly the same reset within a group. The long course crosses three offsets independently in each module, with a 7 m join. The independent unit in each curve is a reset, with repeated variants.

![Completion and conditional pace](spacing.png)

Fast Living completed 24/24 evenly spaced short races, 3/24 at −1.25 m and 13/24 at +1.25 m. Original Living scored 24, 24 and 23. Its own completion collapsed to **4/24 at +0.5 m**. Sensitivity is strongly nonmonotone. Faster policies may have moved into a different gait with different failure regions. The measurements establish spacing sensitivity but do not identify that mechanism. Finisher speed can be strongly selected. See [joint counts and paired changes](spacing.csv).

![Long races across both shifts](modules.png)

The prespecified diagnostic routed the experiment to B versus C. Their long-course practice is identical in duration. The first block gave no evidence of excess loss for Fast at even spacing from the second module alone. The test does not establish that distance is irrelevant in general.

## First validation snapshot, December 26

The labels in the charts refer to Living randomized 74112, its PPO descendants Fast (208041, 12.58M additional decisions) and Living2 (208042, 6.29M), Geometry pilot randomized 207733, Wide gradient cap 206204 (Grad) and the actor midpoint between Living and Fast (Mix2). The interpolation required no new PPO training.

| Biped | Ordinary 24 m | Hard 24 m | Ordinary 48 m | Hard 48 m |
|---|---:|---:|---:|---:|
| Living | 87/96 | 42/48 | 59/96 | 33/48 |
| Fast | 93/96 | 33/48 | 77/96 | 16/48 |
| Living2 | 93/96 | 28/48 | 87/96 | 16/48 |
| Mix2 | 96/96 | 43/48 | 84/96 | 35/48 |
| Geometry | 95/96 | 46/48 | 59/96 | 27/48 |
| Grad | 93/96 | 41/48 | 73/96 | 24/48 |

![Validation frontiers, selected frozen competitors](frontiers.png)

Relative to Living, Mix2 was 3.10% and 3.07% faster on 87 and 53 jointly successful ordinary courses. All three full-rate Living KL 0.5 seeds at 6.29M finished more ordinary long races than Living (66, 67, 64 versus 59). Their hard counts were 33, 29, 30 versus 33. No claim of general self-distillation superiority follows. These are selected candidates on **seen validation data**. [Portable evidence summary](snapshot.json) includes identities, matching opportunities and receipt digests.

## Registered experiment

- Preserve 24 m / 12 s / 3 hurdles and 48 m / 24 s / 6 hurdles, native clock and legal landing. Use the previous 72-case development and 176-case validation panels per distance. Reuse eligible unchanged receipts and score the previously eliminated entrants. The initial inventory contains 1,678 inference identities, including interpolation. Reconcile later generic checkpoints before final selection.
- Continue Fast from the same actor and per-motor exploration, paired fresh critics and optimizers. Seeds 209101–209103. Two 64-unit tanh layers, learning rate 0.0000045, eight environments × 512 decisions, batch 512, seven epochs, ratio clip 0.18, no advantage normalization, γ = 1 and GAE λ = 0.995. Rollout cuts bootstrap. A scored timeout is terminal. Reward is the consecutive legal fraction plus a legal-finish bonus of 1 + 0.10 × unused time fraction. A complete legal finish earns at least 2, every failure at most 1. This is a surrogate rather than an exact race win objective.
- Four short and four long lanes match decision exposure. B draws normal practice. C increases the probability of an extreme signed gap magnitude (1, 1.25] m in hard modules to 50%, preserving heights and directions. Both alternate ordinary and hard practice. Actual encounter counts are logged by lane. A is short only. If both diagnostic blocks are ambiguous, A versus B isolates the effect of length practice. Conditional D increases exposure after at least eight whole-race outcomes and 65% success in the last twelve.
- Complete 1,572,864 decisions per seed per primary arm, recorded at four equally spaced marks. Reassess paired extensions at 2×, 4× and 8× using hard gains, pace, repeatable trends, an individual frontier position and a reversal allowance. A qualifying completion gain with a >3% speed penalty or repeated gains with <1% pace improvement opens matched bonus 0.25 and 0.50 tests. Additional branches include Living2, a qualified interpolant, prior-policy KL 0.125/0.5, original Living, longer GAE traces and adaptive gap practice. The source at the revision in the registration specifies the executable rules. Time and space admission precede each new block.
- After confirmation, diagnose Spring with matched Earth and isolated first-section courses. A newly induced fall on at least 20% of 60 diagnostic starts plus sufficient time admits a secondary matched, exploratory history pilot. It uses 1, 6 and 25 command lags in neutralized input channels, with masked controls. Do not pool those results with hurdles.

## What counts as improvement

Lock the validation shortlist before any new test evaluation. Nominate for ordinary completion, hard completion, speed, the observed frontier and adjacent checkpoints. The leading candidate passes through validation selection against Living. In each fresh panel there are 32 nominal, 96 ordinary and 48 hard layouts at each length. Aggregate three disjoint panels within distance and tier. Retain one common endpoint for the training comparison, including every paired seed.

1. **Parent gain** requires practical advancement versus the inherited policy on both lengths. The primary comparison remains the leading selected challenger versus Living. Report the two separately.
2. **Observed frontier extension** means a nondominated ordinary-course point outside the historical envelope at a given length. Chart speed is conditional on success. Paired contrasts use joint finishers. Strict paired evidence requires both lower bounds nonnegative and at least one positive. A new point alone establishes no statistical superiority.
3. **Overall champion** requires practical wins against every other sealed contender across both lengths, with nominal retention and hard-course safeguards. Additional superiority tests apply multiplicity controls. It is possible to have no champion.

Practical advancement uses the original 2,000 paired bootstrap resamples, 97.5% component intervals, ≥20 joint finishes, and either a positive completion lower bound with speed within 3%, or positive speed lower bound with completion within 5 points. Flag a hard loss ≥10 points or an upper interval below −5 points. Require nominal loss ≤5 points. Holm-adjust secondary one-sided paired completion and pace tests against anchors. Use a conservative all-pairs Bonferroni check for overall claims. Individual-athlete inference concerns unseen courses. The paired continuation seeds share an original career.

## Operating and reproducing the study

On the research host use the existing sibling archives and environment. No raw private checkpoints enter Git. The recorded input roots in the study are the v2 registration, the previous KL and geometry work, SD-HPO, and scored generic milestones. The independent confirmation keys are isolated from previous panels, including the second-module draw. Never reopen an independent bank for selection.

From this branch's extras directory, on a host with the existing generic backfill and capacity gate:

```bash
export OLYMPICS_PYTHON="$(realpath -s ../../.venv/bin/python)"
export OLYMPICS_RESERVE_GIB=20
./run -m unittest finish_line.test_final finish_line.test_decisions fixed_race.test_fixed fixed_race.test_lengths fixed_race.test_worker_capacity
bash finish_line/probe.sh
bash finish_line/service.sh screen
bash finish_line/service.sh campaign
bash finish_line/reports.sh
```

The isolated probe deliberately terminates only its own dummy process. Services are idempotent at completed receipt boundaries. Reuse the registered branch and the same run namespace to recover. Existing services already perform these steps on the project host. Never start a second controller over them. Audit immutable stage records, job configurations, simulator and optimizer snapshots, the confirmation lock and the checksum ledger before using results. Refreshable figures and numerical summaries are available in the local final campaign dashboard. The December 27 and 28 noon copies are retained separately. Companion graphics are generated from diagnostic trajectories.
