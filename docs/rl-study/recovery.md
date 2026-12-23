[Report home](README.md) · [Shared examination](common.md) · [Experimental index](index.md)

# 6.2 · Who should listen to an earlier self?

Imagine you can already clear all three bars. A week of practice makes you faster, but you start clipping the last one. Would a recording of last week's motor commands help? Only if it contains useful answers for the states you reach today. There is also a cheap alternative. Enter last week's athlete.

The earlier report stopped after the [first independent exam](common.md). We can now follow the same athletes through four extra controls, independent replication and stochastic deployment. These are ordinary 24 m Biped races under fixed physics. The standard, shifted and randomized courses vary height and spacing. Use the three-panel mean for each comparison in this chapter.

## What do the additional controls rule out?

Start each continuation from the same Late Spring actor. Give it 32,768 decisions and 384 optimizer steps under each of eight practice seeds. A fresh value network and optimizer accompany the ordinary continuation. Change one ingredient in each of three controls.

* **Smaller steps** reduce the learning rate tenfold, from 0.00002 to 0.000002. Could a gentler practice session be enough?
* **Tether** adds half the squared distance to the earlier actor parameters, including log spreads. It pulls the network weights toward Early. KL pulls motor predictions toward Early on states the learner visits. Similar weights need not mean similar behaviour on approach to a bar.
* **Keep the critic** restores the later value network but resets Adam's running estimates. This tests whether discarding the value estimates caused the decline under further practice.

**Historical resumption** also restores Adam after replaying 7,340,032 earlier decisions. Episodes restart. It retains the historical seven-obstacle training task, its objective, its terminal rate of 0.0000033 and eight rollouts of 4,096 in place of sixteen of 2,048. The equal decision count allows a comparison with that recipe. Several factors change together.

The two snapshots each race 288 times. Early alone passes 72 cases, Late alone 27. Both pass 171 and both fail 18. Repeat each case across eight practices. The columns below follow those four groups in order. Read each cell as the number of legal finishes. “New” means a first pass on an individual test case.

| From Late | Restore /576 | Keep newer /216 | Both /1,368 | New /144 | Total /2,304 | Pass % |
|---|---:|---:|---:|---:|---:|---:|
| PPO | 207 | 162 | 1,079 | 69 | 1,517 | 65.84 |
| Smaller steps | 240 | 156 | 1,106 | 68 | 1,570 | 68.14 |
| Tether | 248 | 159 | 1,113 | 68 | 1,588 | 68.92 |
| Keep critic | 264 | 166 | 1,097 | 72 | 1,599 | 69.40 |
| Historical | 230 | 168 | 1,124 | 65 | 1,587 | 68.88 |
| Copy | 487 | 156 | 1,204 | 86 | 1,933 | 83.90 |
| PPO + KL | 471 | 161 | 1,202 | 102 | 1,936 | 84.03 |
| PPO + PPD | 474 | 146 | 1,209 | 101 | 1,930 | 83.77 |

**A worked example.** Relative to PPO, the PPD-inspired objective adds 267 restored finishes, loses 16 of the newer ones, preserves 130 extra common cases and gains 32 where both had failed. That accounts for all 413 extra finishes. It wins 1,112 head-to-head races but loses 1,031, a net 3.52 percentage points with a descriptive 95% interval from −5.30 to +11.98. A legal finish can still be slow.

**What would we deploy?** Free rollback scores 243/288, or 84.38%. Eight copies of that same score amount to 1,944 passes. PPD trails it by 0.61 points [−5.38, +4.25]. Copy restores the most lost cases. Ordinary KL has the highest observed continuation total. No comparison establishes that PPD beats either one. New passes show that a different policy can solve additional cases. Those counts alone cannot identify acquisition of a new skill.

**Does the deployment rule matter?** On the first 24 keys per panel we tested the clipped mean and two shared streams of sampled actions. Copy fell from 85.76% to 80.47%, KL went from 83.51% to 83.77%, and PPD from 80.03% to 79.43%. Rounding follows the underlying counts. This sensitivity analysis covers 90 actors and 12,960 sampled races. It gives another reason to fix deployment before grading.

## What if we repeat the whole career?

Fifteen compatible records among 170 specialist fits shared one original career. Counting them as independent would inflate the evidence. We trained six more specialists from different initial networks through all six historical stages, keeping the ages at which the original parents had been chosen. We also screened 248 Academy-family histories separately.

| Population | Earlier | Later | PPO | Copy | KL | PPD |
|---|---:|---:|---:|---:|---:|---:|
| Six fixed-age specialists | 93 | 135 | 669 | 397 | 416 | 394 |
| Four verified declines | 496 | 227 | 960 | 1,958 | 1,852 | 1,504 |

Each earlier or later actor faces 288 cases. Each method has four practices per career, with the same 32,768 decisions per practice. The first row has 1,728 cases per snapshot and 6,912 per method. The second has 1,152 per snapshot and 4,608 per method. Average practices within each career before comparing careers.

![Each independent career, with the fixed ages kept separate from the confirmed declines](figures/recovery.png)

**Six fixed ages.** At the Early validation mark the six scored 0, 4, 1, 0, 2 and 0 of 24. None reached the threshold of eight. We have zero qualifying tests of recovery in this group. Across all six, PPD trailed PPO by 3.98 points [−12.15, +0.45]. One still-improving career, 6202, accounted for 269 of the 275 net deficit. An earlier teacher may preserve a weak solution.

**Four selected regressions.** We required an earlier success and later loss on validation, followed by independent confirmation. Of 248 histories, 232 fell below the acquisition threshold, ten lacked the decline and two failed confirmation. The four remaining Coach careers were 4102, 4108, 4111 and the extended 4101. Earlier competence and decline are part of this population's definition. Both Copy and PPD beat continued PPO in all four histories. Copy gained 21.66 points [6.64, 36.72], KL 19.36 [1.91, 36.28] and PPD 11.81 [1.67, 24.24]. Copy versus rollback was −0.56 [−15.00, 15.43]. With four independent pairs the smallest two-sided sign-test probability is 0.125.

**What changed in the story?** Recovery now has conditional support beyond a single specialist. Copy nearly recovered the earlier overall level in these four selected histories. It did so with a different mixture of successes, including 711/2,304 on cases both snapshots failed, versus 263 for PPO. Neither sample justifies a general claim that an earlier teacher improves acquisition or reliably surpasses its own best. The two screens differ in population and opportunities to locate an earlier peak. Keep them separate.

## Which differences survived the full check?

The follow-up declared 14 comparisons before the new examination, with older results already known. An exact two-sided random-sign test exchanges the signs of paired effects under the null. Holm's procedure tests the smallest probability most strictly and adjusts the others in order. Of these 14, **only Coach over Plain** clears the 5% family threshold, at +8.83 points [3.97, 14.61], adjusted p = 0.02734. Coach trails Direct by 1.26 points and Progressive by 2.50. Sequential Academy versus Direct has adjusted p = 0.05078 here. Its earlier, separately registered result stands.

Late PPD beats Late PPO under all eight practice seeds. The unadjusted probability of 0.00781 becomes 0.09375 across the family. It is possible for the paired descriptive interval [+11.98, +23.83] to exclude zero while the family test remains inconclusive. The interval resamples training units and start keys together 10,000 times and addresses a single contrast. The exact test conditions on the starts and the correction covers all 14. Neither more resets nor more continuations create additional original specialists.

**Scoring sensitivity.** Including later cohorts brings the total to 283,104 deterministic trials from 983 distinct policies. The two verdict calculations agreed on every pass and legal prefix. Checking only at command boundaries would change 23 fall flags. Sampling contact at those endpoints plus the final pose misses 589 contacts. The solver and geometric check differ ten times. We use the union. A conservative millimetre screen retains 66,482 of 66,606 passes, changing Coach from 418 to 416 and Progressive from 533 to 532 per 4,608. Direct stays at 476. These checks probe the numerical rule and preserve the registered score.

**Cost.** The four added continuation controls cost 1,048,576 decisions plus 32,768 for practice parity and the historical optimizer replay above. Six independent careers required 95,944,704 decisions. Their continuations cost 3,145,728. The four confirmed regressions added 2,097,152. Existing earlier practices were reused.

[Full audit and intervals](../../extras/standard/AUDIT.md) · [Independent careers](../../extras/standard/evidence/tables/units.csv) · [Scoring checks](../../extras/standard/evidence/tables/judging.csv) · [Recount this chapter](../../docs/rl-study/check_standard.py)
