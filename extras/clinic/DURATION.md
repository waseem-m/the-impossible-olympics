# Does a longer restart solve the landing problem?

**Two matched parents, exploratory follow-up.** Each cell uses the same two Academy graduates and 24 starts each. The [screen](PILOT.md) had one legal finish from Wide. The [longer runs](evidence/duration/summary.csv) repeated every one of the 336 overlapping verdicts and trajectories exactly. Each athlete took 3,145,728 additional actions over the 96 slots. This triples the first screen's extra practice. It does **not** triple the cost of the original 12,582,912-action career.

| After practice | First legal bar | Through two | Legal races | Fell | Touched |
|---|---:|---:|---:|---:|---:|
| Unchanged | 26 | 0 | 0 | 46 | 32 |
| More race practice | 30 | 7 | 1 | 42 | 33 |
| Clearance and recovery rewards | 30 | 6 | 0 | 46 | 36 |
| Broader exploration | 1 | 0 | 0 | 47 | 46 |
| Gentler restart | 16 | 2 | 0 | 46 | 38 |

All denominators are 48. A fall and a touch can occur in the same race. The early Wide success came from 3301 and disappeared. The final Practice success came from 3302. The first and second legal bars became possible more often in two arms. Those gains still rarely survived a complete course. On these parents increasing noise substantially damaged first-bar performance. Longer or differently scaled exploration could do better.

The evidence argues against spending the remaining screen budget on the same intervention. A [sensor and reward comparison](APPROACH.md) tests whether the athlete can make use of more approach information. A [separate teaching experiment](TRANSFER.md) asks whether the original network can execute the skill given informative action labels. The shared expert's earlier training is a real cost. These studies have different learning signals and budgets.

From `extras/`, run `./run -m clinic.pilots compare` for the full receipts, costs and shared records. Each duration fit replays its own trajectory from the same checkpoint. The eight 96-slot fits cost **25,165,824** actions in addition to the 12,582,912 actions of the original 12 short fits. Overlap counts toward computation but adds no independent observations.
