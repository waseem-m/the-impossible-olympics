# What if a runner thinks it has longer?

**Exploratory development test · 21 December 2026**
[Watch the two clocks](films/The_Second_Clock.mp4) · [Try the live comparison](REPRODUCE.md#live-24-m-classroom-final) · [Read the design](CLOCK.md)

The runner sees one number for the fraction of the lesson left. We kept the course, physical deadline and controller fixed and changed how quickly that number fell. At six seconds the normal lane has a value of 0.50. Its twin gets 0.70. Both must finish by **12 seconds**.

The first move was identical in every pair. Eight milliseconds later, observation 17 was the only difference. The mean absolute change in a clipped motor command at that decision was **0.000064**. All 2,688 pairs already differed in at least one motor. From there, the two bodies can meet the next obstacle at different speeds and in different poses.

## What changed?

| Outcome | Normal cue | Slower cue | Slower minus normal | Descriptive 95% interval |
|---|---:|---:|---:|---:|
| Legal finish | 89 of 2,688 | 52 of 2,688 | −1.38 pp | −2.26 to −0.50 pp |
| Consecutive legal jumps from the start, out of 3 | 0.653 | 0.541 | −0.112 | −0.148 to −0.076 |
| Hit at least one hurdle | 1,769 | 1,737 | −1.19 pp | −3.56 to +1.18 pp |
| Fell | 2,398 | 2,458 | +2.23 pp | +0.61 to +3.86 pp |

A fall and a hit can occur in the same race. A student who falls early may never get a chance to hit a bar. Here pp means percentage points. Each interval uses the 16 independent training seeds, first averaging all seven coaches and 24 common starts within seed. The [effects](evidence/clock/effects.csv) are descriptive and unadjusted for multiple comparisons.

* **135 verdicts changed.** Only the normal cue passed in 86 pairs. Only the slower cue passed in 49. Three pairs passed both ways and 2,550 failed both ways.
* **913 jump sequences changed** in the number of consecutive valid clearances before the first failure. The mean count decreased in all 16 training blocks. The legal finish rate decreased in 12 blocks, increased in three and stayed equal in one.
* The clocks often produced two failures with different movements. The [recorded comparisons](evidence/clock/starts.csv) include terminal distance and the full trajectory digest for each lane.

| Coach | Normal finishes | Slower finishes | Changed initial jump count |
|---|---:|---:|---:|
| Direct | 32 | 14 | 190 |
| Progressive | 23 | 16 | 178 |
| Academy | 0 | 4 | 104 |
| Mixed | 11 | 4 | 98 |
| Refreshers | 7 | 8 | 117 |
| No vertical | 3 | 2 | 124 |
| Running first | 13 | 4 | 102 |

Every row uses 384 paired starts. These are repeated measurements of 16 students per schedule. The pooled pattern need not hold for each coach. All four extra Academy finishes came from one training seed. A single timing change does not provide enough evidence to recommend a new input or a new race limit.

## Try this in class

Ask which twin will clear the first bar. Use the original filmed student and start, Academy 3301 at graduation on 333001. The normal lane clears the first bar and falls at 12.39 m. The slower clock produces contact at 3.070 s, a legal second jump, and a later fall at 20.87 m. Neither qualifies. The [film record](films/The_Second_Clock.json) contains the selected checkpoint and the exact command, pose and score records as hashes and timings. The replay holds the first contact and otherwise shows successive 2 ms samples at 50 frames per second during the close-up.

This start is outside the table. The [24 test starts](evidence/clock/audit.json) cover all six height orders equally. The normal lane was checked against the unchanged examiner on all scored poses, results and bar rulings. The slow-cue lane has its own trajectory from the identical reset. These checks and repetitions added no training data. No earlier exam result or checkpoint selection changed.

We can attribute differences in this deterministic test to the changed input, including downstream changes in states and contact. We cannot infer that the actor understands seconds. This short course also cannot identify why athletes failed a different seven-bar live race, where the task, starts and stopping rule change together.
