[Report home](README.md) · [Earlier recovery](recovery.md) · [Variable hurdles](hurdle-test.md)

> **Historical Tier 1 record.** These original studies keep their own test panels and scoring rules. Use the [V4.1 course report](../reports/Impossible_Olympics_Report_20p.pdf) and [current evidence](../../submission/EVIDENCE.md) for the submission.

# 6.3 · Running under changing physical laws

What counts as robust running? If a motor delivers 35% of its drive, a good score after seven seconds of trouble might reflect the remaining thirteen seconds of normal running. We need both the changing race and the full-length fault.

## Three schools, the same motors

For each body we use three matched training seeds. Cat acts every 50 ms. Biped acts every 8 ms. Each can sense the active physical law and time remaining. Nobody gets a countdown to the next shock. The calls below refer to 20-second races, not the original 12.8-second championship or the separate earlier moderate training study. The [reuse audit](../../extras/tier1/REUSE.md) found exactly three compatible Earth Cats. We reused those final policies and trained the other 15 from scratch.

* **Earth (T1)** practises the ordinary law alone.
* **Static (T5)** practises six lanes at a time. Three use Earth and the others use 25% gravity, 5% sliding friction and 35% drive in one leg, respectively. One law holds throughout each race.
* **Switches (T6)** begins with the same lineup. Pair each Earth lane with one altered lane at random. Independently for each pair, choose a whole second from 3 to 11. Swap laws just in that pair for seven seconds, then restore them. There is no reset at a switch. We control the number of motor commands under each law at every step. The poses reached under those laws can differ.

In practice the Biped restarts after falling. Its new pose follows the rest of that slot's schedule, so no allocated motor decision disappears. In evaluation a fall ends progress. Every later measurement carries the same terminal position. A Cat can tumble and carry on. We count time inverted and positive distance without inversion separately, retaining backward slips in the upright score.

At the last scheduled update, each policy faced all nine tests on 96 fresh starts per event. The four fixed races keep one law for 20 seconds. Three races change once and come back. Two start on Earth, split the seven-second challenge between Moon and ice in opposite orders and restore Earth. Those combinations are new to the switching athletes. The five changing tests have equal weight and paired onset times. First take the mean within each seed and test, then average events and seeds.

## How far did they run?

These are mean metres after 20 seconds. A dash between laws gives their order within the seven-second intervention. Dates, budgets, reset families and the score differ from the old championship. E, S and X in the next two tables mean Earth, static and switching **training**, respectively.

| Event or average | Cat E | Cat S | Cat X | Biped E | Biped S | Biped X |
|---|---:|---:|---:|---:|---:|---:|
| Earth | 146.85 | 103.22 | 88.31 | 12.67 | 17.35 | 15.91 |
| Moon | 17.69 | 43.11 | 45.21 | 1.94 | 16.64 | 11.75 |
| Ice | 22.74 | 38.91 | 39.82 | 0.63 | 1.13 | 1.09 |
| Weak leg | 0.47 | 60.00 | 43.95 | 1.60 | 6.79 | 5.39 |
| Moon surprise | 92.35 | 71.46 | 73.21 | 12.00 | 14.75 | 12.61 |
| Ice surprise | 137.92 | 101.09 | 89.40 | 11.78 | 13.25 | 11.44 |
| Motor surprise | 71.18 | 78.61 | 70.78 | 11.56 | 12.85 | 11.04 |
| Moon then ice | 106.85 | 81.77 | 80.02 | 12.00 | 14.69 | 12.48 |
| Ice then Moon | 110.49 | 85.89 | 80.22 | 11.78 | 13.25 | 11.48 |
| Five changing | 103.76 | 83.76 | 78.73 | 11.83 | 13.76 | 11.81 |
| Three altered fixed | 13.63 | 47.34 | 42.99 | 1.39 | 8.19 | 6.07 |
| All nine | 78.50 | 73.78 | 67.88 | 8.44 | 12.30 | 10.35 |

![Fixed and changing races with three training schools for each body](figures/law_races.png)

**R1.** Does switching practice improve distance over static practice on changing races? Per training block the answer is mixed.

| Training block | Earth | Static | Switches | Switches minus static |
|---|---:|---:|---:|---:|
| Cat 101 | 88.78 | 75.80 | 54.21 | −21.59 |
| Cat 67112 | 107.73 | 99.43 | 113.60 | +14.17 |
| Cat 67129 | 114.76 | 76.06 | 68.37 | −7.69 |
| Biped 86201 | 16.13 | 18.79 | 18.81 | +0.02 |
| Biped 86202 | 10.52 | 10.66 | 9.11 | −1.56 |
| Biped 86203 | 8.83 | 11.82 | 7.51 | −4.30 |

Use the unrounded paired differences. The Cat gap is −5.04 m [−21.09, +13.80]. The Biped gap is −1.95 m [−4.17, +0.41]. These are descriptive 95% intervals from 12,000 crossed draws. Each draw resamples matched training blocks and start keys independently, keeping all events and policies together. Three training pairs give little resolution. Even three improvements have a two-sided exact sign probability of 0.25. Holm adjustment over eight planned motor tests, including one gated test set to p = 1, leaves every adjusted probability at 1. This is compatible with meaningful effects in either direction. It cannot establish equivalence.

**What did varied practice cost?** On Earth alone Cat static and switching schools gave up 43.63 and 58.54 m relative to Earth-only practice. In a full race under a weak rear drive they gained 59.53 and 43.48 m, respectively. For Biped, Earth scores gained 4.68 and 3.24 m over the Earth-only group. We did not isolate the causal effect of a particular gait.

**Is the gap specific to switching?** The switching minus static gap on four fixed laws was −6.99 m for Cat and −1.94 m for Biped. Subtract those gaps from the corresponding changing gaps. The Cat contrast becomes +1.95 m [−6.30, +15.32], the Biped contrast −0.004 m [−2.13, +2.46]. Fixed-law tests spend a different fraction of time away from Earth. The original 12.8-second complementary comparison controlled that fraction. The new subtraction is descriptive.

## Who actually felt the disturbance?

The unit is one scheduled trial. Each row below pools 1,440 trials, three training blocks by five events by 96 keys. Reached means at least one command under the first new law. Restored requires at least one after Earth returned. The response and recovery columns measure metres over the two seconds immediately after onset and restoration respectively. The raw outcome always counts every scheduled attempt.

| School | Reached | Restored | Survived | Response | Recovery | Upright m |
|---|---:|---:|---:|---:|---:|---:|
| Cat E | 1,440 | 1,440 | 1,440 | 14.39 | 6.36 | 98.72 |
| Cat S | 1,440 | 1,440 | 1,440 | 10.20 | 6.64 | 80.75 |
| Cat X | 1,440 | 1,440 | 1,440 | 8.84 | 7.33 | 76.28 |
| Biped E | 115 | 0 | 0 | 0.39 | 0.00 | 11.83 |
| Biped S | 425 | 0 | 0 | 1.08 | 0.00 | 13.76 |
| Biped X | 300 | 1 | 0 | 0.85 | 0.002 | 11.81 |

All Cats finish by construction. They spent 2.06, 2.09 and 1.59 seconds inverted on average. Upright scoring keeps their order. **Follow-up accounting.** Relative to static practice, switching Cats were already 4.68 m behind when the fault started. They lost another 2.41 m during it. They gained 0.69 m in the two seconds after restoration and 1.36 m in the remainder. The pieces add to −5.04 m. This [split](../../extras/tier1/evidence/segments.csv) explains where the score accrued. Entry speed, pose and feedback all contribute to each piece.

Only 840 of 4,320 Biped trials reached the first change. Mean applied disturbance time was 0.087, 0.368 and 0.335 s out of seven. Only one trial reached the restored law. Nobody finished a changing race. Even on unaltered Earth just 5, 15 and 27 trials out of 288 per school stayed upright to the end. This is evidence of poor early locomotion under this training recipe. A comparison of recovery controllers in these Bipeds would be uninformative. Counting only surviving athletes would introduce selection bias. The successful historical walker and informed specialists differ in inputs, initialization, schedule or selection. We retained their original experiments.

## Can a rival teach better timing?

**Eligibility.** We considered four ages per switching career using separate selection and development starts. Each Cat qualified at its final update. No Biped met the requirement that 12 of 24 Earth trials reach the final choice at 11 seconds. Even the best reached only ten. The rule preserves an actual timing decision. We kept the ordinary race results and withheld that body's timing studies. This is a feasibility result.

**R2.** Give the opponent one assigned law. At seconds 3 through 10 it can fire or wait, with a forced choice at 11. It observes time, the assignment and 17 current body features. An otherwise identical clock-only policy has those body channels set to zero. The terminal reward is negative final displacement divided by 20. Three state-aware and three clock-only selectors each received 163,840 decisions. All 96 test starts per career remained at risk at every legal slot. Reassign the timing across starts within each runner and law. This preserves which times the rival used while breaking their association with the pose. We recomputed the exact reassignment mean within every resample.

An effective opponent leaves the runner fewer metres. Uniform timing left 77.92, optimized fixed 75.91, time-only 75.58, reassigned 76.26 and state-aware 75.21. The state-aware benefit was +0.70 m over fixed and +1.05 over reassigned. The family intervals were [−0.72, +2.58] and [−0.17, +2.62]. Neither meets the joint claim rule. The earlier warning-based Timing Trap targeted another problem.

**R3.** Freeze each fitted rival. Start one runner from its parent with that rival and one with random onsets, each for 960,000 further decisions. Remove the rival. The ordinary changing average was 80.15 m with rival practice and 79.89 with random practice, compared with 78.73 for their parent. The paired difference was +0.26 m [−2.56, +2.74]. Under an active opponent it was +1.84 m [−1.00, +4.40]. Against-rival performance and ordinary robustness are separate endpoints.

[Scores by event](../../extras/tier1/evidence/tables/scores.csv) · [Matched differences](../../extras/tier1/evidence/tables/comparisons.csv) · [Rival checks](../../extras/tier1/evidence/tables/rivals.csv) · [Hurdles](hurdle-test.md)
