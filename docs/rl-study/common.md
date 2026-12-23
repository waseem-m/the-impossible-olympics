[Report home](README.md) · [Original scores](results.md) · [Curves](curves.md) · [Conclusion](conclusions.md)

# 6.1 · One hurdle track for everyone

Suppose two athletes get the same exam. One practised just the race, the other also studied balance and jumping. To compare their training, pair the same random initializations and give each the same total budget under the same rules. Now imagine giving one a different dashboard, a different reward, earlier training and a coach who can choose when to graduate it. It may win the race. We still do not know which change did the teaching.

The [independent recount](https://github.com/waseem-m/the-impossible-olympics/blob/9108db59085b5407d877f5e2c3de13b19bac43ea/extras/standard/HISTORY.md) and [new protocol](https://github.com/waseem-m/the-impossible-olympics/blob/c57bc43c888dc98124eb4562f6a91e35f9ffda94/extras/standard/PROTOCOL.md) address these questions separately. Here we use **only the sealed main cohort**. This is a fresh development examination. The historical championship bank stays outside this analysis.

## Same course, same pose, different knowledge

* **Standard** has hurdles at 6, 13 and 20 m with balanced permutations of 12, 22 and 32 cm. It tests new starting states in a familiar task.
* **Shifted** places them at 5.5, 13.5 and 20 m with respective levels drawn from the same ordering, each 3 cm taller.
* **Randomized** independently draws each height from 100–360 mm and each position from 5,300–6,400, 12,000–13,800 and 19,100–20,550 mm. All endpoints are inclusive integer millimetres. New combinations need not contain unprecedented heights.

Reuse the same 96 starting poses and velocities per panel (9300000–9300095). Every policy gets its own native readings and chooses its clipped mean action. The biped, motor gains, friction, contact settings, hurdle geometry for that key, 2 ms solver step and 8 ms command interval are common. Model, settings, integration state and trajectory fingerprints provide checks against accidental differences. Rendered clips play no role in judging.

Run 24 m within 12 s. Stop on a fall before awarding a simultaneous finish. A fall means torso height outside the open 0.8–2 m interval or absolute pitch reaching one radian. Require support then at least 80 ms of flight with 15 mm clearance through the crossing, the entire body past the bar, no collision, a foot landing within 250 ms of flight ending and 200 ms of stable follow-through. Three consecutive legal jumps are mandatory. Score at 2 ms even though the actor chooses every 8 ms.

**Audit checks.** Validation used 105,624 races on different keys. The main exam produced 224,352 races from 779 distinct deployments. We allow the same actor to represent several of the 1,689 roles. Each outcome received a second computation of the verdict and prefix, with 2,926 checks using simulator transforms. Command-boundary fall flags differed in 15 cases. Observing contact at command endpoints plus the final pose would miss 486 cases relative to 2 ms samples. Comparing solver flags to the pose test flagged eight. These checks do not reproduce every training reward rule. Of 51,884 legal results, 93 were sensitive to a conservative 1 mm or interpolated-overlap screen, including seven interpolated overlaps. We keep the registered verdicts. [Examiner](https://github.com/waseem-m/the-impossible-olympics/blob/c57bc43c888dc98124eb4562f6a91e35f9ffda94/extras/standard/judging.py) · [Main fingerprint](exam-lock.json) · [Diagnostics](exam/judging.csv).

## Which athlete clears the obstacles?

These are legal **counts**. The denominator applies to each of the three columns. The mean gives each panel equal weight. The last column gives descriptive 95% intervals in percent. Each drawing of a reset key preserves all its panels. We also resample the original training blocks where available. The Spring checkpoint has only reset uncertainty. Its rematches resample eight practices conditional on the same parent. The assisted students share an outside expert.

| Actor or group | Standard | Shifted | Randomized | Per panel | Mean | Interval |
|---|---:|---:|---:|---:|---:|---:|
| Original Academy | 5 | 0 | 5 | 1536 | 0.22% | 0.00–0.69 |
| Original Direct | 99 | 24 | 52 | 1536 | 3.80% | 1.71–6.40 |
| Plain | 8 | 0 | 3 | 1536 | 0.24% | 0.00–0.67 |
| Coach | 219 | 67 | 132 | 1536 | 9.07% | 4.12–14.65 |
| Recent | 41 | 30 | 36 | 1536 | 2.32% | 0.37–5.25 |
| Review | 61 | 7 | 16 | 1536 | 1.82% | 0.17–4.75 |
| Late | 70 | 10 | 24 | 1536 | 2.26% | 0.07–5.53 |
| Direct | 279 | 54 | 143 | 1536 | 10.33% | 4.32–17.73 |
| Progressive | 301 | 54 | 178 | 1536 | 11.57% | 5.32–18.64 |
| Spring Matched | 10 | 47 | 54 | 96 | 38.54% | 33.68–43.40 |
| Spring Early | 90 | 75 | 78 | 96 | 84.38% | 79.86–88.54 |
| Spring Last | 49 | 75 | 74 | 96 | 68.75% | 63.54–73.61 |
| Late + PPO | 360 | 588 | 569 | 768 | 65.84% | 60.59–71.14 |
| Late + Copy | 715 | 596 | 622 | 768 | 83.90% | 80.95–86.68 |
| Late + KL | 719 | 590 | 627 | 768 | 84.03% | 80.95–86.94 |
| Late + PPD | 710 | 583 | 637 | 768 | 83.77% | 80.56–86.85 |
| Assisted · ordinary | 852 | 387 | 733 | 1152 | 57.06% | 51.79–62.82 |
| Assisted · preview | 1004 | 445 | 471 | 1152 | 55.56% | 49.19–61.98 |

The original Academy uses 3301–3316. The next seven unassisted schedules use 4101–4116. **Late** in that group is a curriculum. **Spring Last** is Late Spring, the source of the four rematches below it. The two assisted examples are Academy graduates trained with answers from Early Spring. [Complete scoreboard](exam/board.csv) · [One row per unit and panel](exam/units.csv) · [Degradation](exam/shift_minus_standard_pp.csv). The linked tables contain only the main cohort. See [column definitions](exam/README.md).

Three results change the interpretation.

1. **Generalization depends on geometry.** Coach dropped 9.90 points from standard to shifted, versus 14.65 for Direct and 16.08 for Progressive. Coach averaged 0.89 consecutive clean obstacles and 13.26 m per start. Its successful cases averaged 8.15 s. Failing slow trials can improve this conditional time. On the shifted course, Spring at the matched age actually improved by 38.54 points over standard.
2. **Information can specialize.** Preview in the assisted query group coincided with 152 more standard finishes and 262 fewer randomized finishes than ordinary readings. The two assisted groups also differ in how they use observations during training. A higher standard score does not establish robust extra skill.
3. **Recovery has a cheap competitor.** Ordinary KL, Copy and PPD on Late all scored near 84%, compared with 65.84% for continued PPO. Simply deploying Early also gave 84.38%, without another practice step. This is consistent with recovering a strong policy. It supplies no evidence of a general PPD advantage. The new 14-test family spans later blocks and is left intact for the separate audit.

## How much does the checkpoint matter?

Do the selection **before** the final race. At each checkpoint measure standard and shifted success on 12 validation keys each (9210000–9210011). Pick the most passes out of 24, breaking ties by earlier cumulative age. The full common grid checks 17 snapshots, from zero in increments of 786,432 decisions through 12,582,912. Its nine-check subset takes every other point. Area is trapezoidal average **validation** success on the full common interval. The other four columns are **exam** percentages. Validation measures progress along the way. The separate exam measures what the chosen policy can do. The [earlier learning curves](curves.md#fresh-students) used another grid and another course mix.

| Athlete | Matched budget | Last | Pick from 9 | Pick from 17 | Area |
|---|---:|---:|---:|---:|---:|
| Original Academy | 0.22 | 0.22 | 0.07 | 0.28 | 0.07 |
| Original Direct | 3.80 | 3.80 | 3.73 | 4.58 | 1.97 |
| Plain | 0.24 | 0.24 | 0.13 | 0.13 | 0.04 |
| Coach | 9.07 | 9.07 | 10.37 | 14.52 | 3.38 |
| Recent | 2.32 | 2.32 | 2.19 | 2.39 | 0.52 |
| Review | 1.82 | 1.82 | 2.15 | 2.21 | 0.37 |
| Late | 2.26 | 2.26 | 2.45 | 2.63 | 1.11 |
| Direct | 10.33 | 10.33 | 10.48 | 10.89 | 4.43 |
| Progressive | 11.57 | 11.57 | 15.91 | 17.23 | 7.73 |
| Spring | 38.54 | 68.75 | 44.10 | 67.36 | 27.34 |

At graduation Direct led Coach by 1.26 points. With 17 chances Coach led by 3.63. For Coach the selection contrast was +5.45 points [1.26, 10.33], for Direct +0.56 [−1.37, 2.65], for Progressive +5.66 [1.97, 9.98]. These are descriptive intervals. We did not use them to revise the original last-checkpoint hypotheses. Progressive had the largest area in the fresh cohort.

Spring's nine-point search chose age 4,718,592 and finished **91, 0, 36** on the three panels. With 17 points it chose age 10,223,616 and finished **36, 90, 68**. The separate 25-opportunity search beyond the common horizon chose the historical Early at age 13,893,632. Giving every athlete only the same nine opportunities matters when comparing the first half of the doubled schedules. For example doubled Coach at the common age scored 8.07%, with nine choices 25.43% and at the mandatory doubled endpoint 12.76%. Its full doubled grid is a different interval. Two-checkpoint continuations have only an endpoint chord, and programs with no intermediate weights have no comparable learning curve. [Selection effects](exam/selection_effect.csv) · [Ages and areas](exam/area.csv) · [Curves](exam/validation_curves.csv).

![Performance of the same Spring training history on 144 historical standard starts at different ages](figures/selection.png)

On the **old 144 standard starts**, Spring went from 11 at matched budget to 137 at Early and back to 75 at Last. The matched snapshot was reconstructed. All 15 saved checkpoints and 1,792 numerical training rows matched the replay. These counts belong to the old course panel. [Lineage](roster.md#new-lineages) · [Cumulative ledger](https://github.com/waseem-m/the-impossible-olympics/blob/9108db59085b5407d877f5e2c3de13b19bac43ea/extras/standard/evidence/records/ancestry.csv).

## What the audit can and cannot isolate

| Question | Evidence and interpretation |
|---|---|
| Was the original school experiment comparable? | Yes within its matched 16 blocks and prescribed budget. Same total time leaves different exposure to full-height racing. That is part of the treatment. |
| Is Spring better because of its curriculum? | Confounded. Five ancestors contribute 8,650,752 decisions. Its 413 inputs give a 31,046-parameter actor mean versus 64 inputs and 8,710 parameters. PPO settings, rewards, optimization and historical selection differ. [Fairness matrix](https://github.com/waseem-m/the-impossible-olympics/blob/c57bc43c888dc98124eb4562f6a91e35f9ffda94/extras/standard/FAIRNESS.md). |
| Does Spring rely on its instruments? | On another 96 starts it finished 91 intact, 51 without preview, 67 without landing context and 14 without both. Taking familiar information away at deployment can produce unfamiliar inputs. |
| Do those instruments help learners acquire hurdles? | In the new [factorial pilot](https://github.com/waseem-m/the-impossible-olympics/blob/9108db59085b5407d877f5e2c3de13b19bac43ea/extras/standard/INFORMATION.md), Direct and sequential students had the same 477 input channels and initial parameters. The 413 added channels were neutral or enabled. Two seeds, 1,048,576 decisions each, eight fits. Zero finishes in 384 graduation trials and 1,920 across all ages including graduation. No expansion. The test was too early to identify a completion benefit. |
| Did extra computation alone settle the issue? | The primary Coach controls pay for the auxiliary path. End-to-end costs also include experience, value fitting, evaluation and expert training. See [the cost discussion](results.md#cost-boundaries). |

## From the original exam to the replication

**Continuation controls.** Four new arms with eight paired practices of 32,768 decisions each were trained. Slow PPO, a penalty toward Early's weights and a restored critic use the matched practice task. Restored Adam and critic on the historical reward test another recipe. This is a new episode stream with recovered optimizer state. Its cost includes replaying the last 7,340,032 decisions to recover the moments. The control exam was unfinished in 1.1. [Section 6.2](recovery.md) reports the completed controls.

**Independent careers.** Fifteen compatible specialist records among 170 fits descended from one root. We therefore trained six new six-stage careers, 95,944,704 decisions in all. At the prescribed Early mark the six scored **0, 4, 1, 0, 2, 0** of 24 validation races. None reached the required eight. One improved later. The intended subset of competent then regressed specialists is empty. This weakens any claim that the original acquisition trajectory is typical. It cannot disprove recovery in a competent athlete.

**Selection for recovery.** Within the separate 248 Academy-family histories, 232 failed the earlier competence screen, ten did not decline enough and two declines failed confirmation. Four Coach histories qualified, short 4102, 4108, 4111 and double 4101. The [precommitted design](https://github.com/waseem-m/the-impossible-olympics/blob/c57bc43c888dc98124eb4562f6a91e35f9ffda94/extras/standard/HISTORIES.md) included all six specialists and those four cases in separate blocks, four continuation methods and four practices per history. All 160 continuation fits completed. These selected Coach careers cannot estimate how often self-teaching works for arbitrary athletes. See [all ten careers](recovery.md#what-if-we-repeat-the-whole-career) for the completed comparison.

[Return to results](results.md) · [What to tell the class](conclusions.md) · [Remaining evidence](maintenance.md)
