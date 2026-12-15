# Can a cat learn to win the 80 m hurdles?

**Development result.** Direct competition gave essentially the same win rate as a strong time bonus. The largest observed contrast was between two sensor settings on the frozen parent. The original adaptive cat beat the conservative version much more often, but it also crashed more often. Removing its existing height response for a controlled comparison left all three reward arms running much like that conservative parent. This experiment gives no reason to replace the championship athletes.

[Watch the three rewards race](films/Cat_80m.mp4) · [Watch the matched jump test](films/The_Cost_of_a_Jump.mp4) · [Protocol](DESIGN.md) · [Interactive scoreboard (download and open)](data/scoreboard.html) · [Reproduction](REPRODUCE.md) · [Finish matrix](data/times.csv) · [By seed and course](data/summary.csv)

## Which objective wins?

Seven solid hurdles stand 10 m apart. The fastest legal torso crossing at 80 m wins. A touch, a fall, an unverified jump or missing 30 s disqualifies the athlete. The judge requires passage, flight and landing by the line, including a 10 m run-out after the final hurdle. Times are sampled every 10 ms. The same reset, height order and track are used on both sides.

For legal time t, **Win** pays the fraction of four frozen rivals who failed or took at least t. Failure always earns zero. A shared first is a win. Taking the mean integrates out the draw of one uniform opponent. With no discounting, expected return is exactly the probability of winning that head-to-head event under the specified course and policy distribution. This is a useful scientific control. For example, against a 21 s opponent the Middle reward prefers a sure 24 s finish to a 90% chance of 18 s with 10% immediate failure (2.20 versus 2.16). Their win probabilities are 0% and 90%.

The equivalence does not transfer automatically to a whole field, different rivals, a different tie rule or deterministic deployment of a stochastic policy. PPO uses finite samples and a clipped surrogate. For a classroom race against several simultaneous competitors the relevant terminal indicator is **legal and at least as fast as every legal rival**. Compare Win's 28.29% head-to-head with 2.38% against all four at once. Joint outcomes on the same course matter.

The pool is feasible because lanes are independent. We cached 2,688 deterministic performances, retained failed rivals and exposed no opponent times to the actor. On fresh courses Varied qualified 66.3% of the time in 19.64 s on average among finishers, Pace 84.7% in 20.35 s, Seven 82.0% in 20.01 s and Gauge 76.9% in 19.94 s. All share project ancestry. Usual, Repeat and Vault40 were excluded from reward computation and used as a transfer panel. They were already known during development.

## Confirmation

Eight matched training seeds per cell, 100 common reset keys across seven course families. Each learned row averages seed-level summaries. Each control is one frozen policy. Seconds condition on qualification. All probability columns include failures. Panel includes ties.

| Controller | Legal | Seconds | Legal by 20 s | Panel | Transfer | All four |
|---|---:|---:|---:|---:|---:|---:|
| Safe, true | 86.75% | 20.666 | 3.45% | 28.02% | 30.32% | 2.70% |
| Fast, true | 86.98% | 20.655 | 4.05% | 28.29% | 31.41% | 2.41% |
| Win, true | 86.80% | 20.657 | 3.84% | 28.29% | 31.01% | 2.38% |
| Safe, range | 86.43% | 20.673 | 3.96% | 27.51% | 29.61% | 2.55% |
| Fast, range | 86.79% | 20.654 | 2.95% | 27.87% | 30.82% | 2.18% |
| Win, range | 87.55% | 20.633 | 4.30% | 29.17% | 32.23% | 2.64% |
| Vault, original | 69.43% | 20.001 | 35.71% | 42.89% | 46.67% | 16.29% |
| Vault40, starting gait | 88.14% | 20.650 | 5.57% | 29.71% | — | 3.71% |

Vault40 belongs to the transfer pool, so its self-inclusive transfer comparison is omitted above. Opponent self-comparisons in the data are descriptive only.

* **Primary comparison.** Win scored 6,336 and Fast 6,337 of 22,400 comparisons each. Win minus Fast was −0.004 percentage points (paired 95% t interval −1.96 to +1.95), transfer −0.40 (−2.55 to +1.75). Win minus Safe was +0.26 (−1.11 to +1.63) on the training panel. The eight seed pairs are the replication units conditional on the shared parent and courses. Results do not establish universal equivalence.
* **Why might Win stall?** Of its 6,336 wins, 4,287 came from rival disqualification and 43 were ties. Moving faster only changes payoff when passing a rival time. Outright win rates were 28.09% for Win and 28.01% for Fast. Both failed in 3.40% and 3.41% of their respective pairings. These patterns suggest limited speed feedback. They cannot identify the optimization mechanism.
* **Sensor test.** On wide courses Fast with truthful height won outright 49.38%, lost 46.50%, tied 0.38% and both failed 3.75% against matched range-only Fast. The margin was +2.88 points (−6.90 to +12.65) and qualification changed +0.62 (−5.49 to +6.74). Neither a 10-point advantage nor the five-point qualification safeguard is established. The narrow 26 cm family gave +3.62 points. A secondary 10,000-draw paired bootstrap over both seeds and reset keys gave wide minus narrow −0.75 (−16.88 to +15.00) and the primary reward difference −0.004 (−1.92 to +1.87). Run `./run -m sprint80.uncertainty` in extras. Family comparisons are exploratory.
* **Judging sensitivity.** In 39,200 lanes there were 33,604 legal finishes, 5,382 hits, 205 timeouts, seven invalid finishes and two falls. A separate linear joint interpolation check flagged potential inter-tick overlap for 652 legal finishes. These are model-dependent warnings. Disqualifying every flagged lane on both sides gives 29.86% for Win and 29.68% for Fast. A higher combined score is possible because rivals also fail. Preserve the sampled judge and investigate finer simulation steps separately before claiming continuous clearance.

## When does accurate height help?

With **the same frozen Vault** on the 700 confirmation courses, true height won outright 423 times against a constant 40 cm reading, lost 244, tied once and both failed 32 times. Qualification fell from 617 to 486. On the wide family the record was 64–26 with 10 joint failures. Even constant 26 cm courses gave a 61–35 advantage. A fixed cue can simply be too conservative. This comparison cannot by itself identify a benefit from adapting to variability.

We also held the physical bar and approach fixed and changed only the indicated height. All 80 key-by-bar groups matched on pre-cue pose-history hashes across the 840 probe runs, including marker controls where applicable. Among paired successful clearances reaching the split exit, comparing 40 cm readings to truth gave the following changes over the same 8 m.

| Physical bar | Position | Pairs | Delay | Extra flight | Extra peak gap |
|---|---|---:|---:|---:|---:|
| 12 cm | First | 37 | 145 ms | 117 ms | 20.7 cm |
| 26 cm | First | 35 | 81 ms | 55 ms | 11.3 cm |
| 12 cm | Third | 28 | 180 ms | 132 ms | 24.4 cm |

Gap is the maximum lowest body clearance within one metre of the hurdle. At the first 40 cm bar the 12, 26 and 40 cm cues yielded 0, 12 and 35 verified jumps per 40 starts. The split comparison conditions on success. A cue changes gait, timing and body shape together. It cannot isolate extra height alone as the cause of delay.

In a separate wide-course stress test Vault qualified on 28/40 truthful, 34/40 constant-high, 26/40 late, 18/40 noisy and 0/40 cyclically shuffled readings. Fast and Win with truthful sensors changed from 260 and 257 legal finishes per 320 to 264 and 256 when shuffled. Alternating 8/12 m spacings in the two orders gave Fast 253 and 267, Win 259 and 256. Weak dependence is consistent with retaining the starting gait. The stress test does not prove complete sensor neglect.

## Optimization and scope

The initial screen retained Vault's learned height response. Each entry below averages two seeds and 280 courses per seed. Entries are head-to-head win percentages.

| Learning rate | Native | Safe | Middle | Fast | Sparse | Win |
|---|---:|---:|---:|---:|---:|---:|
| 0.00001 | 46.25 | 44.11 | 43.13 | 42.19 | 41.38 | 44.37 |
| 0.00003 | — | 45.18 | 41.38 | 48.84 | — | 44.91 |

The common four-arm mean selected 0.00003 and Fast. Native used Vault's shaped step reward including displacement, posture, clearance and energy terms, no timeout bonus, and the final full 50 ms decision interval. Other arms settle verified jump credit at termination to avoid revocations. See [exact objectives](DESIGN.md). All used undiscounted returns. Reward scales differ. The small screen cannot isolate every shaping term.

Confirmation zeroed all 37 height-dependent input columns in the actor and critic while allowing updates. Range-only supplies 40 cm, making these features zero. All six cells begin with the same learned 40 cm gait. This is a more demanding question than retaining an already adaptive policy. The pilot and confirmation differ in initialization, budget, seeds and courses. Their gap cannot be attributed to initialization alone.

Gaussian PPO used 1,024 decisions per rollout, four epochs of 256-sample minibatches, clip 0.18, normalized advantages, discount and GAE parameter 1, initial trainable standard deviation 0.014 and zero entropy bonus. Across 68 runs we used 3,801,088 decisions. All 10,014 completed training episodes had their panel outcomes independently recomputed. The 48 confirmatory runs completed 161–173 episodes each in identical assignment order within seed up to the shortest prefix. Equal decisions allow different course counts. Mean approximate KL was 0.0246, mean clipping fraction 25.4%, final standard deviations 0.01397–0.01404. Evaluation took 539 s with 16 workers. This was a short continuation with limited exploration. We did not independently tune action spread, run a discount sweep, or collect a complete action-saturation trace.

The frozen Spring biped qualified 8/40 with true readings, 8/40 at constant 26 and 7/40 at 40. Shortening to three hurdles over 40 m gave 12, 17 and 14. An initial logging failure from a fall-field name collision was fixed before collecting these results. Keep the biped exploratory and prioritize landing stability before a full reward comparison.

**Next decision.** Retain the operational win metric. First compare intact versus neutralized Vault initialization at matched budgets, with both Fast and Win. Include a stronger fixed cue chosen on development courses and count whether rivals finish close enough to supply speed feedback. If the intended event is three runners, freeze pairs and score actual first place against each pair. Any revised pool needs a separate evaluation against the original field.

[Course mapping](../../finals/COURSE.md) covers finite returns, continuous Gaussian policies, exploration, PPO and GAE. Both Haifa offerings, ACML and attributed linked materials remain eligible. Our outcome reward is problem formulation. Frozen caching, geometry and playback are engineering. Pairing and bootstrap intervals are evaluation. No new external RL algorithm, self-play or adversarial training was introduced. The original championship and evaluation bank were untouched.
