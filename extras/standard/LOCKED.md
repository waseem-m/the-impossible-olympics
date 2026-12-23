# The completed Memory Coach study

**Main takeaway.** A runner can keep its balance without becoming a champion hurdler. The same intervention that made standing retention reliable changed hurdle learning in some seeds and failed in others. The [previous snapshot](HISTORY.md) predates the completed matched comparison. Preserve the registered tests below separately from any later re-examination of these graduates.

![Six paired primary contrasts. The balance differences favor Coach. The hurdle intervals include both gains and losses.](figures/memory.png)

Each point represents a **training seed**. The fixed examinations give repeated, paired measurements. The vertical line at zero denotes equal success. The 98.75% intervals belong to the four standing tests and the 97.5% intervals to two race tests. The Student approximation may extend beyond 100 points. For the bounded crossed-bootstrap intervals and the predeclared Holm families see the [retention](https://github.com/waseem-m/the-impossible-olympics/blob/3d66215/extras/memory/evidence/study/summary/primary.csv) and [race](https://github.com/waseem-m/the-impossible-olympics/blob/3d66215/extras/memory/evidence/races/summary/contrasts.csv) records.

## How to separate the questions

| Question and population | Evidence on the registered development examinations | Validity |
|---|---|---|
| Did students who learned standing forget it? | All 80 acquired it at the initial boundary. Severe losses for Plain, Coach, Recent, Review and Late were 12, 0, 8, 16 and 16 out of 16. Coach passed 384/384, Plain 90/384. Coach minus Plain +76.56 percentage points. All four adjusted p values below .008. | **Scientifically sound** for these students and this command. Direct and Progressive had no standing lesson. |
| Does adding the old target to the same PPO curriculum change racing? | Coach 239/1,536 versus Plain 8/1,536. The secondary paired difference was +15.04 points with a descriptive 95% interval of +2.89 to +27.18. Twelve positive seeds, one negative, three tied. | **Valid with explicit qualifications.** Secondary evidence for learning the race, with substantial variability. The mechanism could include regularization or changes in exploration. |
| Does Coach beat training for the race from the start? | Direct 276/1,536, Progressive 297/1,536. Coach minus Direct −2.41 points (−22.93 to +18.11). Coach minus Progressive −3.78 (−24.57 to +17.02). Both adjusted p values 1. | **Scientifically sound** matched package comparison. **Insufficient evidence to determine** superiority or equivalence. |
| Does the student combine old and new skills? | On the same 384 initial poses under two different commands, Coach could stand and run 160 times. Only 39 of these met the active lead-change criterion. No final vertical jump passed. | **Valid with explicit qualifications.** Switching commands, active gait and chaining moves within one race are different tasks. |
| Does transferring a halfway actor speed up learning? | Restarted PPO with the inherited motor mean only. After 1,572,864 further decisions Coach reached 1.95% versus Fresh 1.56%, Direct 6.77% and Progressive 11.20%. Coach began that restart at 4.95%. | **Insufficient evidence to determine** a transferable advantage. Charge the preceding half career to each inherited student. |
| Is more time sufficient? | For the same first four seeds, short Coach 102/384. Spending all extra units on hurdles gave 101/384. Doubling every lesson gave 10/384. Direct went from 57 to 7 and Progressive from 10 to 7. | **Valid with explicit qualifications.** Retimed learning-rate schedules and four paired seeds. A bigger budget offered no consistent remedy across packages. |

**Exposure matters.** The 112 short students each received 12,582,912 decisions and 344,064 optimizer steps. Direct had twice Coach's full-height practice. At matched final-task exposure Direct was only halfway through learning. Its 5.73% versus Coach's 15.56% changes total practice and the learning-rate position. A causal claim about pretraining from those scores alone would be **confounded**. On a separate 24-start learning grid the mean areas were 5.79% for Coach, 7.14% for Direct and 11.91% for Progressive. Final altered-course rates were below 5% for every strategy. The new common panels have their own keys and learning grid.

**What a film can show.** Coach 4101 finished 74/96 hurdles but failed all 24 flat trials. On physically empty ground it reached 16 m on 24/24 with virtual cues and the original clock. In the [complete matched probe](https://github.com/waseem-m/the-impossible-olympics/blob/3d9edc3/extras/cues/COHORT.md), adding cues under that clock helped 24, hurt 45 and tied 43 of 112 runners on six starts each. The broader profile held in four runners, including two Direct students. This is an instructive case of context dependence. It cannot diagnose the population from a single replay.

**Verification and expense.** The [complete release](https://github.com/waseem-m/the-impossible-olympics/blob/3d66215/extras/memory/RESULTS.md) covers 112 short fits, 24 long fits, 128 restarts and 448 deployable mean policies. Training used 2,214,592,512 decisions and about 391 summed worker CPU hours, excluding at least 15,695,872 decisions of interrupted work, screens and examinations. The pooled wall times overlap. The [25.2% auxiliary overhead](HISTORY.md) concerns optimizer work. The matched uncoached control also paid for the auxiliary calculation.

A second geometry check agreed on all 10,752 short standard races at 29,668,761 poses. Interpolation flagged one of 1,002 legal finishes, Coach 4105, key 411059, with a −0.1144 mm margin. Counting it as a miss changes Coach from 239 to 238. Preserve the registered mark. This quantifies one resolution sensitivity and shares geometric assumptions with the main examiner.

To reproduce, check out the linked Memory and cue revisions separately. Follow their offline verification instructions. From this change's `extras` directory, with `M` pointing to the Memory revision's `extras/memory/evidence`, run

```sh
./run standard/recount_studies.py --memory "$M"
./run standard/figures.py /path/to/new-figures --memory "$M"
```
