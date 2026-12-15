# Can the safer jump lose the race?

**Retrospective development analysis and proposed protocol.** No new rollouts or training. Preserve the [20-second study](extras/design/COMPARISON.md). Test a separate 80 m event where the fastest legal finisher wins. Start with the cat, then test transfer of the hypothesis to the biped as a separate competition.

## What the existing records say

The earlier graded-height test asked whether a controller changes its jump. Racing asks whether that change buys time at an acceptable risk. We use Vault and Spring, the seven-bar racers. Gauge and Leap were chosen for a different task.

### Same approach, same solid hurdle, different reading

On a real 12 cm first hurdle, compare a true reading with a false 40 cm reading. The table gives the effect of the higher reading among starts where both made verified jumps. The final column counts successes on a separate real 40 cm obstacle.

| Runner | 12 cm successes, true / told 40 | Both | Extra peak gap | Extra flight | Later whole-body passage | 40 cm successes, told 12 / 26 / 40 |
|---|---:|---:|---:|---:|---:|---:|
| Vault | 96 / 99 | 96 | 23.9 cm | 124 ms | 61 ms | 0 / 24 / 95 |
| Spring | 94 / 100 | 94 | 2.0 cm | 16 ms | 34 ms | 94 / 100 / 95 |

Each count is out of 100. The approach histories match up to the cue. The false high reading delayed passage for 86 of 96 paired Vault jumps and 92 of 94 Spring jumps. Vault rose higher on all 96. Spring did so on only 61. On flat markers, raising the cue from 12 to 40 cm also delayed torso crossing by 45 ms for Vault and 34 ms for Spring among 99 and 100 paired crossings respectively.

**The cue changes timing even without contact.** These data do not identify the time cost of an extra centimetre. A controller can tuck its feet, shift take-off, brake before the bar or land with different forward momentum. Flight time is time in motion. The false high cue sometimes rescued a jump. Calling every large jump wasteful would be premature.

### What changes when speed breaks the tie?

We can recover timestamps at the seventh barrier, which moves between courses. We cannot reconstruct a common 80 m finish time from the summary files. The following **proxy** uses both runners on each of 100 identical courses per row. Require all seven verified jumps and survival through 20 s. A sole qualifier wins. If both qualify, compare first torso crossing at bar seven. Equal ticks tie. Neither qualifying gives no winner. No clock time is imputed for a failure.

| Body, course | Alternative reading | Perfect runs true / fixed | Both | Mean lead of truth among both | Wins true / fixed | No winner |
|---|---|---:|---:|---:|---:|---:|
| Cat, 10–42 cm | 40 | 67 / 83 | 54 | +693 ms | 64 / 32 | 4 |
| Cat, 30–42 cm | 40 | 68 / 75 | 54 | +179 ms | 49 / 40 | 11 |
| Cat, 10–42 cm | 26 | 67 / 30 | 23 | −82 ms | 52 / 22 | 26 |
| Cat, 30–42 cm | 26 | 68 / 2 | 1 | Too few | 67 / 2 | 31 |
| Biped, 10–42 cm | 40 | 27 / 18 | 10 | +45 ms | 23 / 12 | 65 |
| Biped, 30–42 cm | 40 | 27 / 18 | 10 | +44 ms | 23 / 12 | 65 |
| Biped, 10–42 cm | 26 | 27 / 30 | 16 | +2 ms | 20 / 21 | 59 |
| Biped, 30–42 cm | 26 | 27 / 29 | 15 | −104 ms | 13 / 26 | 61 |

No exact ties in these rows. Positive means truth arrived earlier. The varied cat versus 40 cm is the clearest reversal. Truth won 13 alone and 51 of the 54 mutual successes. Fixed won 29 alone and three on time. **Maximizing perfect runs and winning head-to-head recommend opposite policies.** The two race types share keys. Across them both mean height and spread change.

- For those 54 mutual successes the high cue added 0.42 s of total flight. Truth led by 0.706 s at whole-body passage and 0.721 s at the later of passage and landing verification. These alternative clocks give 64–32 and 65–31. They still exclude the run-out to a fixed finish.
- With wins scored +1, losses −1 and other outcomes zero, the mean paired advantage of truth versus 40 cm is +0.32 on varied cat courses and +0.09 on high ones. Approximate 95% intervals across starts are [+0.14, +0.50] and [−0.10, +0.28] using mean ± 1.96 sample standard errors. These exploratory intervals exclude training variation and do not correct for examining several comparisons.
- Selection matters. Comparing mutual successes alone discards most biped starts. A larger success fraction can also compensate for slower movement. Against fixed 26 cm Spring has no persuasive speed advantage. A frozen policy receiving a false reading is different from a policy trained to run without a height sensor.
- Existing scores use sampled contacts. A separate interpolation sensitivity check reduced Vault's 68 perfect high courses to 65. There is no corresponding complete check for all the false-reading arms. Do not silently mix rulings.

### Two existing reward interventions

In each pair the recorded configurations share parent, seed, training budget and all settings except the indicated coefficient. These are individual continuations, not independent replications.

| Contrast, treatment vs control | Course | Mean distance in 20 s | Mean jumps | Perfect / 100 |
|---|---|---:|---:|---:|
| Cat clean-course bonus 42 vs 0 | High | 72.38 / 69.66 m | 6.28 / 5.94 | 71 / 64 |
| Same | Varied | 75.07 / 73.81 m | 6.52 / 6.37 | 80 / 82 |
| Biped pace weight 5.5 vs 0 | High | 25.02 / 20.08 m | 1.60 / 1.09 | 0 / 0 |
| Same | Varied | 23.80 / 21.21 m | 1.48 / 1.31 | 0 / 0 |

The [cat bonus](extras/design/finish.json) paid for seven simulator-clean passages at timeout, a weaker criterion than legal jumps. The [biped bonus](extras/design/pace.json) peaks at 3.55 m/s and decreases above that speed. It rewards time near a target, including time accumulated by staying upright. Distance gains can reflect fewer falls. Neither intervention establishes faster legal finishes.

### Audit trail

Use the full specialist research archive under `extras/results/comparison`. The compact GitHub edition omits raw trials. The following identifies the inputs and calculations for independent reproduction.

- Pair `cat` and `walk` records separately by level and key 94001–94100. Use `starts.csv` fields `all_jumps`, `jumps` and `metres`. Join `bars.csv` by label, level, key and bar. Check seven equal positions and heights across readings. Use `race`, `raceTall`, `raceFixed` for truth, 40 and 26, and `finish/seven` vs `finish/usual` or `pace/load` vs `pace/normal` for reward pairs.
- In `cue1/branches.csv` restrict to `label=race`. Pair by task and key, checking `pre`. Use `low/over`, `under/fixedHigh/high` and `mark12/mark40`. Peak gap is the highest minimum body-to-floor gap within 1 m of the marker. Use `flight` in seconds. Convert `cross`, `passed` and `check` ticks at 10 ms for cats and 2 ms for bipeds. See [judging](extras/measure.py), [cue interventions](extras/probe.py) and [reward definitions](extras/running.py).
- SHA-256 prefixes in order for cat starts, cat bars, walk starts, walk bars and cue1 branches are `d06f6e77b1d2b2`, `9ddf83dc1b60e4`, `f44c5a5c1859e2`, `25cac7930f90f4` and `544fb27acd2f0c`.

## Proposed experiment, pending review

### 1. Lock a real race before optimizing it

- Separate 80 m races for each body. Start at rest from matched perturbations. Use seven solid bars centred at 10, 20, …, 70 m and an initially proposed 30 s limit. The last 10 m reward a controlled landing. Test other spacings separately. Use a 20 s split for continuity with prior work. Extending the horizon changes the problem.
- Time the first torso crossing of 80 m relative to reset using physics ticks. Same-tick finishers share the place. Reject contact with any hurdle, missed passage, missing qualifying flight or landing, fall before finish, or timeout. Retain the [existing thresholds](extras/METHODS.md) including 80 ms flight and 200 ms stable landing. Require all seven passages by the line. If the last landing check is pending, keep simulating only to adjudicate it, without changing the timestamp. Define a fall at the line as a failure. No winner if nobody qualifies.
- Before locking, test for tunnelling and near-grazes using independent capsule geometry and smaller integration steps on development data. Apply the same chosen rule to every arm. Preserve solver flags, sampled gaps, interval uncertainty and a stricter sensitivity analysis. Test delayed trailing-foot contact, landing at the deadline, falls, no qualifiers, exact ties and lane reversal. Validate timing against the underlying poses. Never round before ranking.
- For every arm report legal finishes per start, failure reasons by hurdle, time distribution of legal finishes, and the fraction of **all** starts legally finished by each time t. The latter curve ends at reliability and shows whether fast finishes compensate for failures without assigning an arbitrary time to a crash. Also report paired wins, losses, shared finishes and double failures against the same frozen opponents. Head-to-head results can depend on the opponent. Show a speed–reliability plot and retain alternatives where improving either quantity would worsen the other.

### 2. Diagnose where the time goes with frozen policies

First use fresh development starts on the original 20 s clock. Use 40 independent approaches per body from several speeds and stride phases, split each across physical heights 12, 26 and 40 cm and readings 12, 26 and 40 cm. Include marker-only controls. Match state and action history until the reading becomes visible, with no physical change across readings. Repeat at a later bar, counting how many approaches were actually reached. For snapshots, validate a sample against uninterrupted handoffs from reset.

Record entry at −4 m before the height cue, take-off, torso crossing, trailing clearance, touchdown and exit at +4 m. Log horizontal centre-of-mass speed at each point, the lowest body's peak gap, minimum clearance from the obstacle over the passage, centre-of-mass rise, flight duration, landing speed loss and the next approach. Compare time over equal distances, including the next split. A later take-off can erase an apparent flight penalty. Use separate single-bar tracks when changing spacing would expose the next cue before exit. Report failed exits alongside conditional times.

A high cue that increases foot gap without increasing centre-of-mass rise suggests posture or timing. More flight with unchanged exit time falsifies a simple airtime penalty. A cue can change all motor commands simultaneously. Even a randomized cue identifies the effect of the reading, not the isolated causal effect of height. See [hurdle height and spatiotemporal measurements](https://pmc.ncbi.nlm.nih.gov/articles/PMC8960296/) for measurement ideas and [Extreme Parkour](https://arxiv.org/abs/2309.14341) for a related robot obstacle task. Neither provides a quantitative prediction for these bodies.

Separately pilot the 80 m track with unchanged weights. Keep the original 20 s observation clock clamped at zero thereafter and mark the extrapolation. Evaluate a rescaled clock separately. Do not interpret either as a trained 30 s policy. If fewer than 10 of 40 pilot starts qualify, diagnose three-bar races before seven-bar tuning. Keep full-course failure counts.

### 3. When does the sensor pay?

Use the same fixed positions and seven heights in centimetres. Independently vary mean and spread using mean 26 or 34 plus offsets (−3, −2, −1, 0, 1, 2, 3) multiplied by 0, 1 or 2. Add a wide set (10, 14, 20, 26, 32, 38, 42) at mean 26. Shuffle each set with matched permutations. Include rising and falling orders as secondary checks. This separates height variation from raising every hurdle. A perfectly constant course is a negative control for per-bar information.

Compare a truthful sensor with (a) its own frozen policy receiving a constant, (b) a shuffled reading sequence preserving the course histogram and (c) a separately trained range-only policy. Keep distance, input dimensions, observation scaling and training course mixtures matched. Replace every height-derived channel consistently. Select one fixed reading per body from 12, 20, 26, 32, 36, 40 cm on development data alone. A separate best constant per family gets extra information and is an explicitly stronger benchmark. Never select the best cue separately on each test start.

First test accuracy at 10 m spacing. Then repeat the wide set with gaps alternating 8 and 12 m in both orders, keeping first and last positions fixed. Test one delayed cue and one noisy cue as secondary conditions. Compare common starts and report the change in the truthful advantage from narrow to wide at fixed mean. Do not infer an exact crossover from two bins. If a reversal appears, bracket it on development courses and test that prediction on new layouts.

### 4. Change one incentive at a time

Use the established continuous Gaussian PPO and GAE. Train with a common clock, legal judge, observation convention, initialization within each pair, randomized courses, exploration settings, rollout budget, update counts and stopping rules. Start from a shared flat runner per seed for the sensor comparison so the range-only arm does not inherit a height-trained strategy. Separate any quicker fine-tuning study from this comparison.

Let D be the deadline in seconds, T the legal finish time, I the indicator of a legal finish, and J the number of consecutively certified jumps before failure. A proposed undiscounted score is

**G = J/7 + I × [1 + λ(1 − T/D)].**

Pay 1/7 once per certified jump, then the bracket at a legal finish. Revoke any invalidated provisional credit. End attempts at irreversible disqualification. Set the speed component to zero for failures. Every legal finish outranks every failure on a single episode, but a learner maximizing expected return may still accept more risk for speed. The competition itself always uses the legal finish clock.

| Arm | Question |
|---|---|
| Existing reward on new course | Does changing the event alone create a useful baseline? Keep its native reward documented, including any timeout bonus. |
| λ = 0 | How reliable is qualification with no direct speed bonus? |
| λ = 1 and 4 | Does a moderate or strong time bonus buy faster legal finishes, and at what cost? |
| λ = 1 without J/7 | Does partial credit help learning or reward runners that never finish? |

Use γ = 1 for the proposed finite-horizon score, terminal value zero at the true deadline, and bootstrap only at nonterminal rollout boundaries. Keep a separate discount sensitivity check. Check reward sums against independent logs, critic scaling, entropy, clipping, falls, action saturation and returns at each checkpoint. Report the native reward separately if its discount or scale differs. Do not initially penalize peak height. That could reward near-collisions. Only if the first experiment shows recoverable delays, test a small excess-gap cost as a separate arm, with a fixed margin calibrated on development data. Compare minimum clearance and contact rates.

### 5. Stage costs and decision rules

1. Validate the judge and frozen splits before training. Record simulated seconds per wall-clock hour for each body. Do not budget the biped at the cat's control frequency.
2. Screen five reward arms with truthful cues, two paired pilot seeds and a common step cap per body. Inspect 40 starts per course family. Retain the reliability arm and one speed arm using development-only legal finish curves and wins. Keep failures. Match tuning opportunities, including learning rate and initial action spread. Balance training-track assignments and log actual exposure when early failures change the mix of reached hurdles. Use fixed final checkpoints in confirmation.
3. Confirm the two rewards crossed with truthful versus range-only observations. Start the budget estimate at eight independent paired training seeds per body, four cells per seed, 100 new starts per family. That is 64 training runs across bodies and 44,800 primary evaluations across seven families, excluding frozen controls. Set the final seed count from pilot paired variability and a prespecified meaningful effect before confirming. If resources are tight, preserve independent cat pairs first and label the biped exploratory.
4. Primary contrast per body is truthful versus trained range-only head-to-head win margin under the selected speed reward on the wide set. For transfer, compare that margin with the narrow set of equal mean. For reward effects compare legal finish probability and the all-start finish curve at a development-locked time threshold. Always show the full curve. Summarize within each training pair first, then show seed-level differences and paired uncertainty. For inference over courses as well, resample the common course keys jointly across arms and seeds. Do not count jumps as independent learners.
5. Propose a practical target of a 10 percentage point gain in wins minus losses and at most 5 points lost in qualification. Report a speed–reliability trade-off whenever these disagree. Require uncertainty bounds supporting both criteria for a strong recommendation. If precision is insufficient, report that clearly. Lock thresholds, opponent roster, course generators, seed lists, stopping rules and exclusions before confirmation. Use only new extension partitions. Preserve the original evaluation bank.

**Course scope.** The [course audit](finals/COURSE.md) covers finite-horizon returns, continuous policies, exploration, actor–critic estimates, PPO and GAE. The eligible sources are [Haifa 2027](https://teddylazebnik.com/academia/courses/haifa-rl-2027.html), [Haifa 2026](https://teddylazebnik.com/academia/courses/haifa-rl-2026.html), [ACML](https://acml.teddylazebnik.com/rl-course/) and attributed linked materials. The race objective is our proposed problem formulation. Geometry and rendering are engineering. Pairing, sensitivity analyses and uncertainty estimates are evaluation methods. The external papers motivate comparisons only. Any external algorithm would need a separate research justification, source and course baseline. No learned opponent, imitation learning or new RL algorithm is needed here.
