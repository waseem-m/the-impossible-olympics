# What can an athlete learn from itself?

**The Impossible Olympics · independent scientific audit and experimental report · 23 December 2026**

[Presentation notes](TALK.md) · [Original snapshot](https://github.com/waseem-m/the-impossible-olympics/blob/6434db5787bb009d3eb4316641d7e66e5fe09009/docs/rl-study/README.md) · [Report v1.1](https://github.com/waseem-m/the-impossible-olympics/blob/a4abaabb81eea8f808737ebe48c01f2463e7a330/docs/rl-study/README.md) · [Precommitted protocol](https://github.com/waseem-m/the-impossible-olympics/blob/c57bc43c888dc98124eb4562f6a91e35f9ffda94/extras/standard/PROTOCOL.md) · [Independent careers](https://github.com/waseem-m/the-impossible-olympics/blob/c57bc43c888dc98124eb4562f6a91e35f9ffda94/extras/standard/HISTORIES.md) · [Fairness matrix](https://github.com/waseem-m/the-impossible-olympics/blob/c57bc43c888dc98124eb4562f6a91e35f9ffda94/extras/standard/FAIRNESS.md) · [Reproduce](#reproduce)

**The most reliable gain was keeping an already learned skill.** All 16 coached students retained standing. Adding the standing teacher to an otherwise identical curriculum also helped hurdle performance on a new examination. It did not establish an advantage over spending the same budget directly on racing. A second kind of self-teaching recovered many lost races in a specialist, but reusing the earlier checkpoint was at least as competitive on average. A third kind, teaching a runner to compete after its physics gauge disappears, gave a dramatic medley result at a cost in speed.

This report includes the control and replication examinations that finished **after** the cutoff of [version 1.1](https://github.com/waseem-m/the-impossible-olympics/blob/a4abaabb81eea8f808737ebe48c01f2463e7a330/docs/rl-study/exam-lock.json). It leaves the earlier reports, hypotheses, standings, failed trials and unallocated study waves intact. All new data are development evidence. No legacy championship bank was opened. The analysis and evidence were generated in separate checkouts. This is a computational audit using shared source material. A fully external reproduction would add independent investigators, implementations and hardware.

## Answers for review

| Question | Classification | Conclusion and minimum remaining test |
|---|---|---|
| 1. Identical conditions? | **Scientifically sound** for the registered exam | All eligible controllers faced the same biped, clock, barrier and initial-state checks for each key. Historical training environments differ. A transfer claim needs a separately registered environment. |
| 2. Fair athlete comparisons? | **Valid with explicit qualifications** | The common race ranks actual deployments, including inherited, assisted and composite entries. Report information and deployment cost beside each. |
| 3. Fair training comparisons? | **Scientifically sound** within randomized seed blocks and the stated treatment | Coach vs Plain isolates adding the old target. Coach vs Direct compares two uses of one budget. The latter changes race exposure. A claim about only ordering needs equal lesson doses. |
| 4. Does checkpoint choice matter? | **Scientifically sound** as a measurement of this roster | Giving every short career 17 validation opportunities reversed Coach's descriptive ordering against Direct. Selection effects do not retroactively change graduation. Check other frequencies on new data before prescribing one. |
| 5. Why did Spring beat the original school? | **Confounded or invalid** as a ranking of training strategies | Age, selection, observations, inherited stages, reward and optimization all differ. Removing sensors disrupted a trained policy. Test active versus masked sensors at an age with meaningful clearance before isolating other factors. |
| 6. Retention? | **Scientifically sound** for standing | Coach retained standing in all 16 blocks. A generalist claim needs several previously mastered commands with transitions, assessed without an oracle router. |
| 7. Recovery? | **Valid with explicit qualifications** | Early's predictions recovered many of Late's missing finishes. Four separately screened histories show similar gains from copying. A useful deployment comparison must include free rollback. |
| 8. Acquisition or improvement? | **Valid with explicit qualifications** for a race benefit over Plain. **Insufficient evidence to determine** general improvement beyond the previous best | Progress on hurdles and new passes are real. Historical advice, controlled preparation and prior competence can all contribute. The physics combination improved on one event and lost distance overall. Test independent parents, speed-matched approaches and unseen sequences. |
| 9. Does PPD add value over simpler options? | **Insufficient evidence to determine** | The gain over PPO did not survive the new 14-test family. Copy, ordinary KL and rollback were competitive. A superiority or equivalence test needs independent skilled careers, a meaningful margin and enough power. |
| 10. Generality across careers? | **Insufficient evidence to determine** for regressed specialists | All six new specialist careers missed the early competence gate. Reporting six zeros for recovery would be wrong. Reproduce acquisition before testing recovery among regressors. |
| 11. What can we defend? | **Valid with explicit qualifications** | Explain the causal standing intervention, measured acquisition trade-off, conditional recovery, and physical consequences of privileged supervision. Leave universal algorithm rankings out of the talk. |

## One physical examination

The [common exam](https://github.com/waseem-m/the-impossible-olympics/blob/c57bc43c888dc98124eb4562f6a91e35f9ffda94/extras/standard/PROTOCOL.md#reset-measurement-and-integrity) covered the original seven curricula (3301–3316), seven new schedules (4101–4116), six long strategies in four of those blocks, the specialist career and rematches, opening programs, assisted and unassisted learning screens, the two-head study, later controls and replications. The [inventory](evidence/records/inventory.csv.gz) lists 5,360 candidate records. The [2,285 role assignments](evidence/records/participants.csv.gz) include identical policies used more than once. Simulation and uncertainty both respect reuse. Cats, flat-only runners, interrupted fits, incompatible controls, oracle choices and tuning runs do not enter the biped examination.

**Before scoring**, we froze the [course generator](https://github.com/waseem-m/the-impossible-olympics/blob/c57bc43c888dc98124eb4562f6a91e35f9ffda94/extras/standard/courses.py), distributions, eligibility, all age opportunities, tie rules and [confirmation screen](https://github.com/waseem-m/the-impossible-olympics/blob/c57bc43c888dc98124eb4562f6a91e35f9ffda94/extras/standard/HISTORIES.md). Development reset keys start at 9102000, validation uses 9210000–9210011, confirmation uses 9420000–9420023. Final evaluation uses 9300000–9300095. The selection code reads validation results only. Only complete blocks entered. The [selection seals](evidence/records/selection.json) and [code hashes](evidence/records/seal.json) preserve those decisions. No tuning followed the answers.

| Verification | Measured evidence |
|---|---|
| Start parity | The [288 course-key rows](evidence/records/physics-final.csv) contain 96 unique state and 96 pose/velocity hashes. All three courses use the identical state for the same key. Each heat checks that timestamp-zero fingerprint before action. |
| Mechanics and geometry | One body/joint/motor fingerprint, one collision settings fingerprint and one structural fingerprint. The full binaries have 108 hashes for six standard permutations, six shifted permutations and 96 new layouts. Each gate is a grounded 0.11 m deep, 0.70 m wide solid box with common contact settings. The model must match the exact requested arrangement. |
| Course distributions | Standard at 6/13/20 m with 12/22/32 cm in balanced orders. Shifted at 5.5/13.5/20 m with 15/25/35 cm in corresponding orders. The randomized panel independently samples height from 100–360 mm and positions from 5300–6400, 12000–13800 and 19100–20550 mm, inclusive. New keys test repeated starts. New combinations test layout transfer. Heights can overlap prior practice. |
| Controller and solver | Native observation scaling, task and clock semantics, clipped deterministic mean, CPU inference. Six commands at 125 Hz, four MuJoCo 2 ms steps per command. Check nine positions and velocities, the joint and actuator model, structure, solver options and collision fields. [17 controller probes](evidence/records/probes.csv) complement the per-heat checks. |
| Race | First fall, finish or deadline, fall taking precedence at the same time. Torso height must stay strictly between 0.8 and 2 m and absolute pitch below 1 radian. Cross 24 m within 12 seconds. |
| Adjudication | Every crossing needs prior support, ≥80 ms of flight with ≥15 mm clearance, the entire body beyond the far edge, no solver or geometric hit, foot support within 250 ms of flight ending and 200 ms stable follow-through. Prefix is the consecutive legal count from the start. No skipping a failed hurdle. |

### What changed at 2 ms resolution?

The training loop can check a fall at a command boundary. The [examiner](https://github.com/waseem-m/the-impossible-olympics/blob/c57bc43c888dc98124eb4562f6a91e35f9ffda94/extras/standard/judging.py) independently reconstructs the earliest fall and each legal crossing from every recorded pose. It also checks contact from capsule geometry and the physical solver. A missed contact in a command-only subsample is an intentionally coarse diagnostic. The training proxy also accumulates solver contacts and has its own shaped rewards.

* **283,104 deterministic trials**, 983 distinct deployments. All primary verdicts and legal prefixes agreed with the second calculation. The first key of every actor-panel combination and flagged cases yielded 3,677 native-transform checks. They agreed. Both calculations share the simulator and some geometry assumptions.
* On 146,535 trials the scored endpoint came before the simulator stopped. Usually this was the remaining fraction of a command. In **146** trials it was more than three ticks earlier. A brief disqualifying pose could be followed by apparent recovery, in one case with 4,563 ticks (9.126 s) until the simulator stopped. Every truncated run was scored as a fall or a disqualification. No later progress was credited. The binary fall flag itself changed in only **23** cases. The endpoint time and the final flag answer different questions.
* Command endpoints plus the final pose missed geometric contact on 589 trials. The solver and full geometric contact flags disagreed on ten. The verdict uses their union. Exclusive failure categories assign contact first, followed by fall, timeout or another invalid result. [Per-deployment diagnostics](evidence/tables/judging.csv).
* Among 66,606 passes, 124 were sensitive to a 1 mm clearance check, including 11 interpolated overlaps. A conservative tally retains 66,482. Coach changed from 418 to 416, Direct stayed 476 and Progressive changed from 533 to 532 of 4,608 each. The original 10,752-race geometry recheck was separate and flagged one borderline pass. See [locked evidence](LOCKED.md). No historical ruling changed. Denser independent collision sampling would be the next numerical check.

The original cat sprint used five 10 ms steps, 12.8 s and 40% gravity, 25% friction and 35% drive. The later exhibition used 25%, 5% and 35%. The 20-second biped physics experiment used its native action clock and weakened **left-leg** drive. The common hurdle exam uses Earth physics. The [full comparison matrix](https://github.com/waseem-m/the-impossible-olympics/blob/c57bc43c888dc98124eb4562f6a91e35f9ffda94/extras/standard/FAIRNESS.md) explains why these measurements are never pooled.

## Which athletes performed best?

This is a **deployment comparison**. Counts are legal finishes. The denominator applies to each course separately. The mean weights courses equally. Prefix counts legal hurdles out of three, metres include failures and seconds are conditional on passing. A fast conditional average can result from slow entrants failing. The small screens, other curricula and all checkpoint roles appear in the [full board](evidence/tables/board.csv), [individual actors](evidence/tables/athletes.csv) and [original units](evidence/tables/units.csv).

| Deployment | Standard | Shifted | Random | Per panel | Mean % | 95% interval | Prefix | m | Legal s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original sequential | 5 | 0 | 5 | 1536 | 0.22 | [0.00, 0.69] | 0.32 | 9.10 | 10.54 |
| Original Direct | 99 | 24 | 52 | 1536 | 3.80 | [1.71, 6.40] | 0.65 | 12.50 | 9.12 |
| Plain | 8 | 0 | 3 | 1536 | 0.24 | [0.00, 0.67] | 0.29 | 8.99 | 10.50 |
| Memory Coach | 219 | 67 | 132 | 1536 | 9.07 | [4.12, 14.65] | 0.89 | 13.26 | 8.15 |
| Recent | 41 | 30 | 36 | 1536 | 2.32 | [0.37, 5.25] | 0.43 | 11.10 | 8.93 |
| Direct | 279 | 54 | 143 | 1536 | 10.33 | [4.32, 17.73] | 0.98 | 15.07 | 7.35 |
| Progressive | 301 | 54 | 178 | 1536 | 11.57 | [5.32, 18.64] | 0.93 | 14.66 | 6.34 |
| Coach ×2, extra races | 94 | 26 | 27 | 384 | 12.76 | [0.78, 26.39] | 1.15 | 14.32 | 6.67 |
| Coach ×2, stretched | 9 | 0 | 0 | 384 | 0.78 | [0.00, 2.08] | 0.28 | 8.46 | 10.19 |
| Spring matched | 10 | 47 | 54 | 96 | 38.54 | [33.68, 43.40] | 2.20 | 22.08 | 7.40 |
| Spring Early | 90 | 75 | 78 | 96 | 84.38 | [79.86, 88.54] | 2.74 | 23.41 | 7.20 |
| Spring Late | 49 | 75 | 74 | 96 | 68.75 | [63.54, 73.61] | 2.61 | 22.97 | 7.28 |
| Late + PPO | 360 | 588 | 569 | 768 | 65.84 | [60.59, 71.14] | 2.56 | 22.98 | 7.30 |
| Late + KL | 719 | 590 | 627 | 768 | 84.03 | [80.95, 86.94] | 2.73 | 23.24 | 7.26 |
| Late + Copy | 715 | 596 | 622 | 768 | 83.90 | [80.95, 86.68] | 2.73 | 23.32 | 7.23 |
| Late + PPD | 710 | 583 | 637 | 768 | 83.77 | [80.56, 86.85] | 2.73 | 23.29 | 7.26 |
| Blend program | 717 | 768 | 655 | 768 | 92.88 | [89.97, 95.57] | 2.92 | 23.82 | 7.30 |
| Expert demonstrations | 642 | 211 | 501 | 1152 | 39.18 | [31.71, 47.69] | 1.83 | 19.07 | 7.00 |
| Expert queries | 852 | 387 | 733 | 1152 | 57.06 | [51.79, 62.82] | 2.25 | 22.17 | 7.17 |
| Queries with preview | 1004 | 445 | 471 | 1152 | 55.56 | [49.19, 61.98] | 1.92 | 17.80 | 7.32 |
| Fresh with queries | 927 | 323 | 761 | 1152 | 58.19 | [52.08, 64.76] | 2.26 | 22.04 | 7.14 |

**Blend** had the highest observed three-panel mean among the registered last deployments shown on the full board. It combines policies from one specialist lineage with a hand-timed change. It costs more at inference, and the historical [speed series](https://github.com/waseem-m/the-impossible-olympics/blob/a4abaabb81eea8f808737ebe48c01f2463e7a330/docs/rl-study/experiments.md#can-we-improve-the-finish) missed its joint criterion. This descriptive rank is subject to selection across many contestants.

**Distribution shifts.** Coach lost 9.90 points from standard to shifted and 5.66 to randomized. Direct lost 14.65 and 8.85. Progressive lost 16.08 and 8.01. Coach had 2,697 contact-first failures, 1,443 fall-first failures, one timeout and 49 other invalid attempts. A failure label describes an observed event. It does not identify the underlying cause. Compare [all changes including uncertainty](evidence/tables/shift_minus_standard_pp.csv).

**Outside expertise.** On the same paired 12 graduates, querying an expert on the student's states produced +17.88 points [8.25, 26.94] over training on the expert's demonstrations with ordinary sensors. In the assisted query group, adding preview gave +152 standard successes but −262 randomized, with mean difference −1.50 points [−8.59, 5.32]. This is external information. A fresh query student also had a very competitive score. No independent second expert was trained.

**Separation by design.** The policy with a separate stationary head can return the same race actions by construction. On this bank four routed or unchanged cases (paths-conditional, questions-conditional, route-recover and rollback) all got 1,972/3,456. The shared question policy got 977/3,456. This illustrates output protection under a trusted task indicator. It cannot show spontaneous composition without that indicator.

## Which methods taught better?

The [original recount](HISTORY.md) covers the old Academy and selected specialist. The [locked study](LOCKED.md) covers standing, cues, learning efficiency and duration. Their original tests remain authoritative for those questions. The **new exam** measures these same policies on fresh starts and additional distributions. It is a correlated follow-up using the same training histories.

The figures below are paired differences in percentage points. Each training seed contributes its within-block difference. Spring tests have eight practice seeds conditional on a single history. We keep the three panels together for a key. The 95% intervals are descriptive percentiles from 10,000 crossed resamples of units and keys. For a single frozen actor only keys vary. Intervals do not correct for multiplicity. The exact two-sided random-sign tests condition on these keys and assume exchangeability of signs under the null. Holm correction applies to all 14 tests together. That family was declared after earlier results were known, before the new exam.

| Contrast | Units | Pass Δ | 95% interval | Positive / tied / negative units | Raw p | Holm p | Net wins Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sequential − Direct | 16 | -3.58 | [-6.18, -1.41] | 1/3/12 | 0.00391 | 0.05078 | -3.58 |
| Revisit − Sequential | 16 | +0.82 | [-0.20, +2.15] | 6/8/2 | 0.19531 | 1.00000 | +0.82 |
| Coach − Plain | 16 | +8.83 | [+3.97, +14.61] | 12/3/1 | 0.00195 | 0.02734 | +8.81 |
| Coach − Recent | 16 | +6.75 | [+0.56, +13.26] | 11/3/2 | 0.05542 | 0.44336 | +6.73 |
| Coach − Direct | 16 | -1.26 | [-10.79, +6.64] | 9/0/7 | 0.78442 | 1.00000 | -2.24 |
| Coach − Progressive | 16 | -2.50 | [-10.37, +5.73] | 6/0/10 | 0.55933 | 1.00000 | -3.88 |
| Late + PPD − Late + PPO | 8 | +17.93 | [+11.98, +23.83] | 8/0/0 | 0.00781 | 0.09375 | +3.52 |
| Late + PPD − Late + Copy | 8 | -0.13 | [-3.65, +3.21] | 5/0/3 | 0.95312 | 1.00000 | -0.74 |
| Late + PPD − Late + KL | 8 | -0.26 | [-3.60, +2.99] | 4/0/4 | 0.83594 | 1.00000 | -1.91 |
| Late + PPD − Lower rate | 8 | +15.62 | [+11.11, +20.14] | 8/0/0 | 0.00781 | 0.09375 | +1.26 |
| Late + PPD − Tether | 8 | +14.84 | [+10.37, +19.62] | 8/0/0 | 0.00781 | 0.09375 | +5.51 |
| Late + PPD − Early | 8 | -0.61 | [-5.38, +4.25] | 4/1/3 | 0.59375 | 1.00000 | -4.43 |
| Late + Copy − Late + PPO | 8 | +18.06 | [+13.28, +22.83] | 8/0/0 | 0.00781 | 0.09375 | +7.73 |
| Early + PPD − Early | 8 | -1.43 | [-6.34, +3.43] | 2/0/6 | 0.08594 | 0.60156 | -0.09 |

[Full paired table](evidence/tables/comparisons.csv) · [Wins, tied or both disqualified, losses by unit](evidence/tables/head_to_head_by_unit.csv). Net wins are wins minus losses divided by **all** matched races, in percentage points. A single legal athlete wins. Two legal athletes compare finish times. Equal legal times and two failures tie.

* **Retention versus racing.** The earlier locked tests found that all 80 preparatory athletes had acquired standing and 0/16 Coach versus 12/16 Plain students lost it severely. Coach's standing difference over Plain was +76.56 points. Its **race** advantage over Plain was originally secondary. On the common exam it is the only contrast in this family passing Holm at .05. It also won 417 starts and lost 11. The intervention is adding the frozen target. We have not shown that remembering standing mediates the whole improvement.
* **Choice of curriculum.** The original Academy's registered sequential-minus-Direct estimate was −5.99 points with adjusted p=.0195. The new follow-up is −3.58, Holm .05078. Keep both. The new 4101–4116 Coach beat Direct on mean completion in nine of 16 seed blocks, yet lost the overall average and won 369 versus 472 head-to-head. Seed magnitude matters. The calculated differences against Direct and Progressive allow practical effects in both directions.
* **Choice of continuation.** All eight PPD practices beat continued Late PPO on completion. With only eight pairs the smallest possible two-sided exact p is .0078125. Here Holm gives .09375. Earlier predeclared rematch intervals and these adjusted tests have different outcomes, panels and testing families. There is no contradiction and no license to pick the smaller p. Neither null results nor close aggregate scores demonstrate equivalence.
* **Winning versus completing.** Late PPD finished 413 additional races relative to Late PPO, yet won 1,112 matched races and lost 1,031. The net racing margin was +3.52 points [−5.30, 11.98]. A large gain in reliability need not make the athlete consistently faster.

## Equal checkpoint opportunities

![The historical Spring checkpoint trajectory, marked at matched, selected and terminal ages](figures/selection.png)

A common curriculum slot costs 32,768 decisions. Compare 17 validation ages at slots 0, 24, …, 384 or the nine-point subset every 48 slots. Give every eligible age 12 standard and 12 shifted starts, including its inherited experience. Select the most legal finishes, breaking ties by earliest age. No final keys, randomized geometry results or choice of lucky training seed enter that decision. Integrate validation success by trapezoids and divide by covered decisions. The first four score columns below are **exam percentages**. Area is **validation percent**, on two courses over the common horizon.

| Method | 12,582,912 | Last | Pick from 9 | Pick from 17 | Area |
|---|---:|---:|---:|---:|---:|
| Original sequential | 0.22 | 0.22 | 0.07 | 0.28 | 0.07 |
| Original Direct | 3.80 | 3.80 | 3.73 | 4.58 | 1.97 |
| Plain | 0.24 | 0.24 | 0.13 | 0.13 | 0.04 |
| Memory Coach | 9.07 | 9.07 | 10.37 | 14.52 | 3.38 |
| Recent | 2.32 | 2.32 | 2.19 | 2.39 | 0.52 |
| Direct | 10.33 | 10.33 | 10.48 | 10.89 | 4.43 |
| Progressive | 11.57 | 11.57 | 15.91 | 17.23 | 7.73 |
| Spring career | 38.54 | 68.75 | 44.10 | 67.36 | 27.34 |

1. **Ordering.** Direct led Coach by 1.26 points at graduation. With 17 chances Coach led by 3.63. Coach selected earlier in 14/16 seeds and gained 5.45 points [1.26, 10.33] against its own last policy. Direct gained 0.56 [−1.37, 2.65] and Progressive 5.66 [1.97, 9.98]. Direct and Progressive led Coach on time-averaged validation. A selection benefit does not retroactively change a registered final-checkpoint comparison.
2. **One historical specialist.** The common budget lands at `cadence/long/960`. On the old 144 standard starts Spring went 11 → 137 → 75 at matched, Early and Late. On the new exam the matched athlete did better on shifted than standard. Nine opportunities chose 4,718,592 decisions (91/0/36 on the three panels). Seventeen chose 10,223,616 (36/90/68). The extended 25-opportunity search chose 13,893,632 (90/75/78). The last time point is 15,990,784 (49/75/74). Those 25 chances are not shared with a short curriculum. Report them as a within-career observation.
3. **More time.** The doubled schedule has 17 checks through 25,165,824 and a shared nine-check subset through the ordinary budget. With four paired learning histories, Coach with extra racing scored 8.07% at ordinary age, 25.43% with nine validation choices through that age and 12.76% at the last doubled mark. Doubling all lessons instead produced 0.78% at that last age. Rates, effective target time and optimizer schedules changed. See [the original four-seed curves](https://github.com/waseem-m/the-impossible-olympics/blob/a4abaabb81eea8f808737ebe48c01f2463e7a330/docs/rl-study/curves.md#twice-the-budget).
4. **Uneven archives.** The supervised screens have ages 0/4/8/16/32 and a three-point shared subset 0/16/32. PPO and supervised stages have different costs. For endpoint-only resumption tests, connecting start and end produces a chord. The intermediate trajectory is unknown. Hand-engineered deployment changes have no meaningful training area. No missing checkpoints were interpolated. The historical specialist's final stage was reconstructed, matching all 15 archived snapshots, its first rollout and 1,792 numeric log rows apart from elapsed time.

[Validation series](evidence/tables/validation_curves.csv) · [Opportunities and area](evidence/tables/area.csv) · [Selection effects](evidence/tables/selection_effect.csv) · [Every individual choice](evidence/records/curves.csv) · [Fixed athlete against fields](evidence/tables/fixed_spring_vs_field.csv).

## What the earlier self restored

The [older rematch](HISTORY.md#recovery-and-method-ranking-are-different-questions) added 177 net finishes with PPD over PPO, 161 on the standard course. It also showed ordinary KL leading PPD 677 to 661 and Copy at 659/768. That denominator counts eight practices of one specialist. We reused all archived practices. We added exactly eight paired seeds (86426–86433) for each new control and retained the original 32,768-decision, 384-update continuation budget.

* **Controlled PPO** starts from Late's action distribution with a fresh critic and optimizer. Lower rate changes 0.00002 to 0.000002. Tether adds 0.5 times the sum of squared distances of actor parameters and log spreads to Early. Critic restores Late's critic, clearing optimizer history. The same practice task and paired opening streams apply.
* **Historical PPO** restores the full actor, critic and Adam state at 86,016 updates. It restarts episodes at the terminal rate 0.0000033 on the historical seven-obstacle objective. Eight rollouts of 4,096 replace 16 of 2,048. This asks if resuming that recipe helps. It cannot isolate the effect of Adam moments.
* **Copy** minimizes forward KL to Early at states chosen by the current learner. Ordinary KL adds half that divergence to PPO. The [PPD-inspired](https://github.com/waseem-m/the-impossible-olympics/blob/c57bc43c888dc98124eb4562f6a91e35f9ffda94/extras/standard/FAIRNESS.md#objective-and-optimization) arm further weights the penalty by the current-to-old action density ratio floored at 0.84 and differentiates through that weight. The teacher targets come from the same lineage. **Rollback** executes Early directly and uses no optimizer.

Classify each matched course and key using **only the two fixed snapshots**. Of 288 cases, Early alone passed 72, Late alone 27, both 171 and neither 18. Repeating those denominators for each of eight practices gives the columns below. Values are passes. A gain among cases both parents failed is a new outcome on an old skill. It cannot by itself identify a new skill.

| Continuation | Recover /576 | Keep newer /216 | Keep common /1,368 | New pass /144 | Total /2,304 | Mean % | 95% interval | Δ vs rollback |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Late + PPO | 207 | 162 | 1079 | 69 | 1517 | 65.84 | [60.59, 71.14] | -18.53 |
| Lower rate | 240 | 156 | 1106 | 68 | 1570 | 68.14 | [63.80, 72.57] | -16.23 |
| Tether | 248 | 159 | 1113 | 68 | 1588 | 68.92 | [63.72, 73.91] | -15.45 |
| Critic | 264 | 166 | 1097 | 72 | 1599 | 69.40 | [62.98, 75.04] | -14.97 |
| Historical | 230 | 168 | 1124 | 65 | 1587 | 68.88 | [64.32, 73.35] | -15.49 |
| Late + Copy | 487 | 156 | 1204 | 86 | 1933 | 83.90 | [80.95, 86.68] | -0.48 |
| Late + KL | 471 | 161 | 1202 | 102 | 1936 | 84.03 | [80.95, 86.94] | -0.35 |
| Late + PPD | 474 | 146 | 1209 | 101 | 1930 | 83.77 | [80.56, 86.85] | -0.61 |

PPD's **+413** net passes over PPO split exactly into **+267** recovered, **−16** on newer cases, **+130** on common cases and **+32** on previously failed cases. Copy recovered the largest count of lost starts. Ordinary KL kept nearly the same number of Late-only cases as PPO. Any of these changes can reflect timing or state-dependent behaviour. This accounting is descriptive, with overlapping training ancestry and no causal attribution to particular joint skills.

Only 14 fewer successes separated PPD from rollback (1,930 versus 1,944 on the repeated denominator). The paired difference was −0.61 points [−5.38, 4.25]. The conservative, tethered, restored-critic and historical controls occupied a narrow 68–70% range. PPD was ahead of each by 14–16 points descriptively. It did not establish a gain over copying or ordinary KL. Moving forward from Early with PPD itself scored 82.94%, below Early's 84.38%. [All parent-defined cells](evidence/tables/recovery.csv) · [Breakdown by unit](evidence/tables/recovery_by_unit.csv).

### What changes under sampled actions?

Apply the trained Gaussian spreads before clipping. Use the same two streams of standard-normal draws for each policy on the **first 24 keys of each panel**, for 90 distinct deployments and 12,960 sampled races. Compare the deterministic mean on those exact keys only. Sampled percentages average the draws within each start. The final column is a descriptive 95% interval on the change in percentage points. For a fixed actor only the keys vary.

| Policy | Mean action % | Sampled % | Change | Interval |
|---|---:|---:|---:|---:|
| Lower rate | 68.75 | 61.02 | -7.73 | [-15.45, +0.44] |
| Critic | 68.06 | 61.28 | -6.77 | [-14.15, +0.00] |
| Historical | 68.75 | 61.20 | -7.55 | [-15.62, +0.52] |
| Tether | 65.80 | 63.11 | -2.69 | [-10.68, +4.86] |
| Late + KL | 83.51 | 83.77 | +0.26 | [-5.47, +6.42] |
| Late + Copy | 85.76 | 80.47 | -5.30 | [-10.42, -0.09] |
| Late + PPD | 80.03 | 79.43 | -0.61 | [-6.25, +6.08] |
| Late + PPO | 64.58 | 59.90 | -4.69 | [-14.24, +4.60] |
| Fixed Early | 83.33 | 77.08 | -6.25 | [-17.36, +4.86] |
| Fixed Late | 70.83 | 67.36 | -3.47 | [-14.60, +7.64] |

The Late continuations illustrate why a deployment rule belongs in the protocol. Copy lost 5.30 points under sampling, whereas ordinary KL changed by +0.26. These sensitivities are exploratory, with two streams and one original specialist. They do not establish a reliable ordering of algorithms. The [full deployment table](evidence/tables/deployment.csv) includes the Early continuations.

## Independent replication

![Two sets of original careers, showing the difference between fixed-age and regression-selected comparisons](figures/recovery.png)

**Can the historical demonstration be replicated at the same two ages?** The [170-fit historical screen](evidence/records/walkers.csv) found 15 compatible entries from **one** original career. We therefore ran the [fixed six-stage recipe](https://github.com/waseem-m/the-impossible-olympics/blob/c57bc43c888dc98124eb4562f6a91e35f9ffda94/extras/standard/HISTORIES.md) from six distinct initializations. Each new career trained its own five parents, advancing at the historical checkpoint numbers, without an outcome-dependent search. Each career used its own distinct opening policy and simulation stream. They do not repeat the discovery process that picked it.

At final-stage update 1,280, require ≥8/24 validation finishes and a decline of ≥6 by update 1,792. A second, disjoint check requires ≥16/48 and a decline of ≥8. The [six profiles](evidence/records/screen-specialist.csv) at the two fixed ages were **0, 4, 1, 0, 2, 0** then **0, 10, 0, 0, 2, 0** out of 24. None reached early competence. Career 6202 actually improved from 9 to 24 out of 48 on the second check. The qualifying recovery sample has size **zero**.

**What if the earlier self really was stronger?** We also [screened 248 archived Academy-family fits](evidence/records/screen-academy.csv), selecting the earliest best eligible earlier checkpoint on the validation grid and verifying the required drop separately. Of these, 232 fell below the acquisition criterion, ten lacked the required drop and two drops failed confirmation. Four Coach careers from distinct seeds qualified. Three followed the ordinary schedule. Seed 4101 used the double-budget study. This is a selected population of regressions, with more chances to find a prior peak than the fixed-age specialist test.

In **both** groups we gave each of four treatments the same four practice seeds 86426–86429 for 32,768 decisions apiece, always using a teacher from the same career. Every fixed-age specialist entered, including all non-regressors. The table gives raw legal finishes. Divide the two snapshots by 288 each and the four continuations by 1,152 each. Average practices within a career before comparing careers. Never combine the two groups into a ten-career effect.

| Original career | Earlier | Later | PPO | Copy | KL | PPD |
|---|---:|---:|---:|---:|---:|---:|
| academy-4101 | 152 | 47 | 197 | 634 | 584 | 223 |
| academy-4102 | 89 | 41 | 215 | 613 | 654 | 564 |
| academy-4108 | 111 | 68 | 254 | 358 | 361 | 405 |
| academy-4111 | 144 | 71 | 294 | 353 | 253 | 312 |
| specialist-6201 | 0 | 0 | 0 | 0 | 0 | 0 |
| specialist-6202 | 63 | 104 | 519 | 209 | 232 | 250 |
| specialist-6203 | 15 | 16 | 90 | 120 | 108 | 84 |
| specialist-6204 | 1 | 0 | 3 | 1 | 3 | 0 |
| specialist-6205 | 14 | 15 | 57 | 67 | 73 | 60 |
| specialist-6206 | 0 | 0 | 0 | 0 | 0 | 0 |

* **All six new specialists.** Early scored 93/1,728 (5.38%), Late 135/1,728 (7.81%). PPO scored 669/6,912 (9.68%), Copy 397 (5.74%), KL 416 (6.02%) and PPD 394 (5.70%). PPD minus PPO was −3.98 points [−12.15, +0.45], one gain, three losses and two ties. Career 6202 alone contributed 519 PPO successes and 269 of the 275 net deficit. When learning was still improving, matching an earlier policy could hurt. We have **no estimate** of recovery among competent regressors in these six.
* **Four confirmed regressions.** Earlier scored 496/1,152 (43.06%), later 227/1,152 (19.70%). PPO scored 960/4,608 (20.83%), Copy 1,958 (42.49%), KL 1,852 (40.19%) and PPD 1,504 (32.64%). Relative to PPO, Copy gained 21.66 points [6.64, 36.72] and PPD 11.81 [1.67, 24.24], both positive in all four. KL gained 19.36 [1.91, 36.28], positive in three. Copy minus simply running the earlier actor was **−0.56** [−15.00, 15.43], positive in two. PPD trailed that rollback by 10.42 points.
* **What changed despite similar totals?** Across those four regressions Copy recovered 771/1,396 lost passes versus PPO's 347, kept 98/320 newer passes versus 89, and passed 711/2,304 cases where both snapshots failed versus 263. That mix differs from rollback. It does not identify the underlying motor skills.

These are conditional, descriptive comparisons. Even four unanimous nonzero differences give a minimum two-sided exact sign probability of .125. Wide crossed intervals and selection on a verified decline warrant caution. The [unit scores](evidence/tables/units.csv), [differences](evidence/tables/comparisons.csv) and [matched outcomes](evidence/tables/recovery_by_unit.csv) retain the failed and improving careers.

## What explains Spring?

The [historical check](HISTORY.md), [training matrix](https://github.com/waseem-m/the-impossible-olympics/blob/c57bc43c888dc98124eb4562f6a91e35f9ffda94/extras/standard/FAIRNESS.md), [checkpoint ledger](evidence/records/ancestry.csv) and [configuration records](evidence/records/recipes.json) support several explanations at once. These are the checkpoints actually used to create Late. Updates in this table refer to rollout rounds.

| Parent or final stage | Round kept | Readings | Actor mean parameters | Decisions to date |
|---|---:|---:|---:|---:|
| bound/six | 2,048 | 33 | 6,726 | 4,194,304 |
| runup/track | 1,024 | 99 | 10,950 | 6,291,456 |
| reserve/again | 384 | 269 | 21,830 | 7,077,888 |
| stride/rapid | 512 | 269 | 21,830 | 8,126,464 |
| horizon/fast | 128 | 269 | 21,830 | 8,650,752 |
| cadence/long | 1,792 | 413 | 31,046 | 15,990,784 |

Round 960 of the last phase matches the Academy age of 12,582,912. Early at 1,280 had 13,893,632. Another 13,107,200 decisions were spent **past** the selected parent ages on branches the final policy did not inherit. The [complete inventory](evidence/records/inventory.csv.gz) and [participant ledger](evidence/records/participants.csv.gz) distinguish checkpoint roles, repeated deployments, inherited age and extra training. This accounts for the selected path. It does not make an exploratory historical search into a controlled initialization.

| Design choice | Academy family | Final historical phase of Spring |
|---|---|---|
| Policy input and output | 64 inputs, 8,710 mean parameters | 413 inputs, 31,046 mean parameters, including extra preview, phase and landing information |
| Policy form | Two hidden layers of width 64, six means and six log spreads | Same hidden widths and actions. Previous weights are inherited and transformed. |
| γ and GAE λ | .993 and .965 | .998 and .995 |
| Adam rate, clip | .00022 to .00004, .20 | .000027 to .0000033, .16 |
| Rollout and update | 16 × 128, seven epochs, batch 256 | 8 × 512, six epochs, batch 512 |
| Spread setting | .50 at initialization | .06 in the stage configuration. Inheritance can change the effective starting distribution. |
| Training reward | v2 skill objectives or racing progress, posture, flight, landing, collision, effort and fall terms × .06 | Different speed, clearance, posture and cost terms, including passage 1,575, hit cost 425 and fall cost 470 before scaling by .005 |
| What decides the exam | The common independent judge | The same judge, even if the training proxy rewarded an illegal jump |

**Removing information from a trained specialist** cut its historical passes from 91/96 to 51 without preview, 67 without landing context and 14 without both. Removing expected inputs can produce unfamiliar states. That probe cannot identify how much each sensor improves learning.

**Giving learners the features from the beginning** was a separate [controlled pilot](INFORMATION.md). Direct and sequential schedules each had seeds 5201 and 5202. All used 477 channels and 35,142 mean parameters. The extra 413 input columns started at zero. One treatment always saw exact zeros in those channels. On obstacle tasks the other could train them on Spring's additional readings. No running normalization leaked the missing features. Initial actions and the first rollout matched within information pairs. Equal dimensions control nominal capacity, though unused edges cannot add effective capacity.

At 1/12 of a career we saw **zero legal finishes** in 384 graduation races and none in 1,920 across ages. Prefix progress did not clear the expansion threshold. One evaluation worker encountered an identical-content cache collision. All eight training receipts were intact. The [repair](pilot_replay.py) reused seven graded fits and evaluated only the missing eighth with the original weights. Both incident and repair were retained. **No escalation.** A later test needs a fixed, independently justified age with nonzero success rates or an earlier skill that can already be measured reliably. We cannot allocate a share of Spring's advantage to sensors, extra age, special practice or tuning.

## Can a runner teach itself to handle changing laws?

The [Blind Medley](https://github.com/waseem-m/the-impossible-olympics/blob/a108fe4ae27ebea5d4d42d7ccc7f1f69d414ce1b/extras/surprise/README.md) closes a different gap. Our [previous opponent and defence work](https://github.com/waseem-m/the-impossible-olympics/blob/a4abaabb81eea8f808737ebe48c01f2463e7a330/docs/rl-study/results.md#timing-and-defence) taught an attack time or chose a response. Here one Switch biped teaches a version of **its own motor controller** to run without a physics gauge. The student uses 128 ms of body and command history to adjust the weights on the frozen original's hypothetical reactions to four possible laws. The teacher knows which law is actually active in practice. No learner receives the true setting or warning at test. Frozen motor features limit the claim to combining existing skills.

* In the first trial, weak motors accounted for only 2–3% of actual practice decisions. The [second design](https://github.com/waseem-m/the-impossible-olympics/blob/a108fe4ae27ebea5d4d42d7ccc7f1f69d414ce1b/extras/surprise/BALANCE.md) assigned exactly two of eight bodies to every law each tick, even after falls. Reset and sequence distributions also changed. Compare treatments **within** this design. PPO, PPO plus motor imitation, imitation only, and PPO plus law labels used the same architecture, opportunities and two practice seeds. The two pilots added 524,288 and 1,048,576 decisions respectively to a shared 19,857,408-decision parent.
* **Combination.** On Earth → quarter gravity → 5% friction → Earth, motor imitation with PPO survived 17/32 versus PPO's 0/32 and travelled 32.21 versus 26.48 m. Both practices improved. This learner had no direct Moon-to-ice transition in the new practice, but the historical teacher had seen medleys. Direct label supervision reached 13/32 and 32.25 m.
* **Retention and speed.** Across all changed events the same student survived 59/128 versus 35/128 yet travelled 29.11 versus 30.21 m. It kept all 32 Earth survivals but gave up 10.33 m against its frozen parent there. Only one of 128 trained trials survived 35% left-leg drive. Copy gained 1.78 m in pooled changed distance over PPO, with opposing directions across seeds.
* **Unexpected change.** Both student and PPO were upright in 91/128 races two seconds after onset. Two seconds after restoration the counts were 59 and 35. Displacement **from restoration to two seconds later** averaged 2.14 versus 1.29 m including zeros. The student already travelled less in the two seconds before onset (5.13 vs 6.35 m). The [film](https://github.com/waseem-m/the-impossible-olympics/blob/a108fe4ae27ebea5d4d42d7ccc7f1f69d414ce1b/extras/surprise/films/The_Blind_Medley.mp4) shows a real survival advantage on a fixed start. Slowing before danger remains an alternative to better feedback after the switch.

Neither approach cleared the joint advancement rule. Before claiming general acquisition, train independent parent policies, include a deliberately slower PPO control, and exchange controllers from identical states **and histories** on separately generated sequences. The three-course hurdle evidence cannot supply those missing replications. The older 12.8-second cat, later exhibition and these 20-second biped races [differ in body, clocks and multipliers](https://github.com/waseem-m/the-impossible-olympics/blob/c57bc43c888dc98124eb4562f6a91e35f9ffda94/extras/standard/FAIRNESS.md#which-physical-results-can-travel). Their distances should stay separate.

## What did the computation buy?

Count an athlete's inherited experiences once in its lifetime. Count any repeated computation again on the research bill. A rollout decision, an optimizer step, a teacher query and a scored trial answer different accounting questions. Wall hours below sum individual worker elapsed times, including contention. Parallel jobs can overlap. They are unsuitable for estimating the elapsed length of the campaign.

| Work | Fits or stages | Decisions | Optimizer steps | CPU h | Worker elapsed h |
|---|---:|---:|---:|---:|---:|
| Memory and matched controls | 112 | 1,409,286,144 | 38,535,168 | 247.59 | 527.26 |
| Double-budget cohort | 24 | 603,979,776 | 16,515,072 | 108.15 | 225.75 |
| Existing rematch, reused | 64 | 2,097,152 | 24,576 | 0.50 | 2.30 |
| Reconstruct historical optimizer | 1 | 7,340,032 | 86,016 | 1.02 | 1.04 |
| Four additional continuation controls | 32 | 1,048,576 | 12,288 | 0.19 | 0.20 |
| Practice parity check | 1 | 32,768 | 384 | <0.01 | <0.01 |
| Six new specialists | 36 stages | 95,944,704 | 1,769,472 | 10.47 | 10.68 |
| Their continuations | 96 | 3,145,728 | 36,864 | 0.29 | 0.29 |
| Archived regressions | 64 | 2,097,152 | 24,576 | 0.21 | 0.21 |
| Matched sensor pilot | 8 | 8,388,608 | 229,376 | 1.72 | 1.81 |

* **Original studies.** With [128 restart tests](https://github.com/waseem-m/the-impossible-olympics/blob/3d662155909ea06754a31420622571ce1397fd9e/extras/memory/evidence/study/restart-ledger.csv) the Memory program totals 2,214,592,512 decisions and about 391 summed worker CPU hours. At least [15,695,872 interrupted decisions](https://github.com/waseem-m/the-impossible-olympics/blob/3d662155909ea06754a31420622571ce1397fd9e/extras/memory/evidence/study/interrupted.csv), prior screening and scoring cost extra. The [optimizer benchmark](evidence/records/padded_control.json) took median 203.891 ms with the auxiliary path off, 254.545 ms at zero weight and 255.302 ms with coaching for 56 minibatches. The ≈25.2% overhead compares coaching with the unpadded path. Among the actual matched runs, average CPU seconds per fit were 7,862 for Coach and 7,813 for padded Plain. This descriptive 0.63% difference measures a different comparison. Direct had twice their full-race practice at equal total decisions. See [exposures and times](evidence/records/duration.csv).
* **Additional work.** The last seven rows cost **117,997,568 decisions**. Restoring the critic as a separate control added 262,144 to the initial three-arm estimate. This accounting includes the extra exact replay to recover optimizer moments. Prior historical reconstruction and the 6,144-decision engineering preflight are separate. See [phase receipts](evidence/records/career_phases.csv), [continuations](evidence/records/continuations.csv) and [pilot](INFORMATION.md). The specialist and archived continuation cohorts consumed 14,155,776 and 9,437,184 teacher rows respectively, including repeated optimizer passes. Missing query fields do not imply free labels.
* **Evaluation.** The [batch ledger](evidence/records/simulation_cost.csv) counts 410,664 requests, 274,915,592 motor commands and 30.73 worker CPU hours including repeated requests. Counting each distinct path once gives 407,808 paths and 272,644,491 commands. These include screening, validation and noise checks. Only 283,104 distinct deterministic races enter the final leaderboard. Scoring and training costs are separate.
* **Outside assistance.** An expert-query student used 262,144 new decisions, plus any student's original education (12,582,912 for a graduate). A dedicated teacher adds 13,893,632 decisions, or about 1,157,803 per student if exactly 12 share one expert. Report the teacher's search separately. Sharing a teacher across 12 students creates no new expert lineages. Rollback costs no new training, though finding a good checkpoint costs validation.

## Names for what the athletes learned

PPO with Gaussian actions is the [course foundation](https://github.com/waseem-m/the-impossible-olympics/blob/c57bc43c888dc98124eb4562f6a91e35f9ffda94/extras/standard/FAIRNESS.md#method-boundary). The project identifies distillation and feedback methods as attributed research extensions. MuJoCo integration, rendering, deterministic checks and resampling are supporting tools.

* **Continual learning** asks what survives later practice. **Self-distillation** uses motor predictions from the same career, such as an early standing teacher, Recent's previous policy, or a privileged version of Switch. Applying the teacher as a loss changes how the learner trains.
* **External expert distillation** uses a separate career. **Behaviour cloning** fits demonstrations on a fixed collection. **Interactive imitation** queries a teacher where the learner actually visits. The teacher's origin and the choice of states are distinct. In these rematches, Copy matches Gaussian policies on student states.
* **Checkpoint rollback** simply deploys an old policy. **Architectural preservation** can protect a frozen branch or route a command to a dedicated head. Success with a protected path does not show that one mutable controller remembered both behaviours. Diagnose forgetting only after documenting acquisition. Diagnose recovery only after documenting a decline.

## Reproduce

From the root of the evidence checkout at this revision, use an isolated export of the examiner. The clone must contain the engine commit from PR #18. Use the [recorded environment](evidence/records/seal.json) for exact comparisons, including NumPy 2.3.1. Use ordinary Python with assertions enabled. These checks read the released evidence and start **no training or new races**.

```sh
set -eu
data="$PWD/extras/standard"
export OLYMPICS_PYTHON=$(command -v python3)
export PYTHONDONTWRITEBYTECODE=1
"$OLYMPICS_PYTHON" "$data/crosscheck.py"
"$OLYMPICS_PYTHON" "$data/pilot_review.py"
root=$(mktemp -d)
git archive c57bc43c888dc98124eb4562f6a91e35f9ffda94 \
  extras/standard extras/run extras/archive_store.py extras/test_archive_store.py | tar -x -C "$root"
(
  cd "$root/extras"
  ./run -m unittest standard.test_review test_archive_store
  ./run -m standard.review --source "$data/evidence/records"
)
```

[Independent integer check](crosscheck.py) verifies the hashes, reconciles the paired 14 tests and recounts the independent-career cells. The [examiner](https://github.com/waseem-m/the-impossible-olympics/blob/c57bc43c888dc98124eb4562f6a91e35f9ffda94/extras/standard/review.py) recomputes all 14 result tables from the [committed records](evidence/records/manifest.json) and checks them against the release. Both paths passed. The integer check is independent arithmetic on shared measurements. It is not an independent simulator. The [full research instructions](https://github.com/waseem-m/the-impossible-olympics/blob/c57bc43c888dc98124eb4562f6a91e35f9ffda94/extras/standard/README.md) describe how to reproduce the simulator procedure in a new namespace with the private archives. Preserve this final exam as a single-use evaluation. Use fresh validation and test data for any later redesign.
