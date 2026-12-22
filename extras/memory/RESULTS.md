# Remembering how to stand and learning to race

**Completed development study · 22 December 2026.** When shown a stop command, every Memory Coach graduate passed all 24 balance tests. When asked to race, those same graduates finished 239 of 1,536 attempts legally. Protecting an early skill worked. Its effect on learning to race depends on the comparison.

[Live classroom exercise](PLAY.md) · [Registered retention study](PROTOCOL.md) · [Separate race comparison](EXTENSION.md) · [Longer careers](LONGER.md) · [All individual graduation results](evidence/races/summary/endpoints.csv)

## What the teacher did

Each student began by learning to stand still. Coach kept its own early policy and 8,192 observations of balance practice. During later PPO updates it also fitted the old motor means on those observations. The [two-seed screen and rule](SELECTION.md) chose the weight of 30 before the 16 fresh training seeds. Plain followed the same curriculum with zero weight. Recent compared against its own policy at the beginning of the **current update**, using the same old states. Review mixed refresher practice into the race block. Late moved one early balance lesson near graduation. Neither used a distillation gradient.

All five practised the same skills for the same number of decisions. Each of the 16 blocks (4101–4116) also included two [matched PPO baselines](EXTENSION.md) with the same initial weights. Direct spent all 128 units on the race. Progressive spent 32 units on low bars, 32 on medium and 64 on full height. The other five also spent 64 on the full race. A unit cost 98,304 decisions. Every 128-unit student received 12,582,912 decisions and 344,064 Adam steps. The independent examiner ran deterministic policies on the same starts with the same 64 observations. Graduation always used the last checkpoint.

## Retention

| Strategy | Stand /384 | Severe losses /16 | Recover after a push /384 | Run 16 m /384 |
|---|---:|---:|---:|---:|
| Plain | 90 | 12 | 20 | 72 |
| Coach | **384** | **0** | 147 | 160 |
| Recent | 195 | 8 | 55 | 187 |
| Review | 3 | 16 | 7 | 146 |
| Late | 9 | 16 | 26 | 111 |

All 80 students in this comparison acquired standing by the initial boundary. Severe loss required an initial ≥18 passes, decline of ≥12 and final ≤6, out of 24. The earlier Academy cohort's 13/16 losses remain a separate result. Direct and Progressive had no standing lesson, so their zero final balance passes cannot count as forgetting.

The [four paired primary contrasts](evidence/study/summary/primary.csv) favour Coach under both prespecified intervals and Holm-adjusted sign tests. Versus Plain the mean gain was **76.56 percentage points**. The 98.75% paired Student interval was +46.72 to +106.40 and the crossed bootstrap interval was +48.70 to +100.00. The unbounded Student approximation can extend outside possible effects. Versus Recent the gain was +49.22 points (+13.16 to +85.28, crossed +18.49 to +79.95). All adjusted p values were below .008. The independent units are the 16 training seeds.

[Standing and running histories](figures/memory/commands.png) · [Push recovery](figures/memory/push.png) · [Losses and acquisition by skill](evidence/study/summary/retention.csv)

On [distinct commands from identical starts](evidence/study/summary/commands.csv), Coach both stood and ran on 160 of 384 pairs. Just 39 of those also met the lead-change check. It passed **zero** vertical-jump tests at graduation. The result is specific to what was protected. The moving and push tests did not receive standing supervision at exam time.

## The race at equal total cost

A legal result requires three clean jumps, stable landings and a 24 m finish within 12 s. Each seed faced 96 standard starts and 48 altered courses. A fall, missed jump, hit or timeout counts against the athlete. The final two columns use the separate, common 24-start learning grid. Area is the time-averaged legal fraction from initialization to graduation. Sustained success requires ≥6/24 on two adjacent checks.

| Schedule | Standard /1,536 | Altered /768 | Mean prefix /3 | Area | Sustained /16 |
|---|---:|---:|---:|---:|---:|
| Plain | 8 | 1 | 0.37 | 0.08% | 0 |
| Coach | 239 | 31 | 1.19 | 5.79% | 4 |
| Recent | 46 | 18 | 0.60 | 1.05% | 1 |
| Review | 65 | 0 | 0.83 | 0.74% | 0 |
| Late | 71 | 5 | 0.63 | 1.97% | 1 |
| Direct | 276 | 33 | 1.31 | 7.14% | 3 |
| Progressive | 297 | 30 | 1.26 | 11.91% | 5 |

[Learning curves](figures/race/race.png) · [Graduation](evidence/races/summary/final.csv) · [Individual seeds](evidence/races/summary/seeds.csv) · [Paired outcomes](evidence/races/summary/paired.csv)

* Against Plain, which isolates adding the memory loss, the observed gain was +15.04 points (descriptive 95% interval +2.89 to +27.18). Twelve seed differences were positive, one negative and three tied. This is a [secondary outcome](evidence/races/summary/secondary.csv). Standing retention alone does not explain the mechanism.
* The two [new primary contrasts](evidence/races/summary/contrasts.csv) were inconclusive. Coach minus Direct was −2.41 points (97.5% paired interval −22.93 to +18.11). Coach minus Progressive was −3.78 (−24.57 to +17.02). Both adjusted p values were 1. Neither superiority nor equivalent racing performance follows. Coach beat Direct in 186 paired races and lost 272, with 1,078 double failures.
* At the same **full-height exposure** of 6,291,456 decisions Direct had 5.73% success and Coach had 15.56%. Direct was only halfway through its total training. The exposure comparison changes age, earlier practice and the learning rate. On altered courses every method scored below 5%. There is substantial room for improvement.

### What transfers?

At unit 64 copy only the motor mean network into new PPO, reset optimizer, critic and exploration, and give each 1,572,864 more decisions without coaching. Include a random Fresh reference. On 48 paired starts per seed, Coach went from 4.95% before these updates to 1.95% at the end. Fresh ended at 1.56%, Direct at 6.77% and Progressive at 11.20%. Coach’s advantage over Plain in the intact career does not establish that inheriting an actor alone produces rapid acquisition. Preparation cost is additional to these restarts.

[Restart curves](figures/race/transfer.png) · [Original five and Fresh](evidence/study/summary/learning.csv) · [Transfer by seed](evidence/races/summary/transfer.csv)

## Would twice the time help?

The [resource gate](evidence/allocation.json) fixed four paired seeds before grading. Six schedules trained from initialization, with the same doubled learning-rate calendar, for 25,165,824 decisions each. Compare like seeds. The reference column uses those four students only. Each entry counts legal finishes out of 96 per seed.

| Schedule | Short total /384 | Extended 4101 | 4102 | 4103 | 4104 | Extended total /384 |
|---|---:|---:|---:|---:|---:|---:|
| Direct | 57 | 2 | 1 | 3 | 1 | 7 |
| Progressive, double each stage | 10 | 4 | 1 | 1 | 1 | 7 |
| Plain, extra racing | 0 | 0 | 2 | 0 | 0 | 2 |
| Plain, double each stage | 0 | 0 | 0 | 0 | 0 | 0 |
| Coach, extra racing | 102 | 37 | 60 | 4 | 0 | 101 |
| Coach, double each stage | 102 | 6 | 0 | 4 | 0 | 10 |

Extending the original lessons was no consistent remedy. For Coach at equal long age, doubling every stage instead of spending the extra time racing yielded −23.70 points (descriptive 95% interval −71.46 to +24.06). It shortened the prefix in all four seeds. Extra racing kept a similar pooled count to the short career while changing which seeds performed well. The four-seed study is too small for a general ranking. Longer horizons also change annealing.

[Curves](figures/long/long.png) · [Matched budgets](evidence/length/matched/doubled.csv) · [Same-age and exposure contrasts](evidence/length/summary/contrasts.csv) · [Per-seed outcomes](evidence/length/summary/major.csv)

## Audit, costs and reproduction

The [second geometry calculation](evidence/geometry/geometry.csv) re-integrated 10,752 standard graduation races at 29,668,761 poses. Endpoints, hits, jumps and verdicts agreed. A separate between-sample sensitivity check flagged **one** of 1,002 successful finishes (Coach 4105, key 411059, −0.1144 mm interpolated margin). The registered ruling stands. Rejecting that one result would change Coach to 238/1,536. Shared geometry assumptions and solver discretization remain limitations.

The 112 short careers, 24 long careers and 128 restarts used 2,214,592,512 decisions and about 391 summed worker CPU hours. This excludes screens, examinations and [interrupted work](evidence/study/interrupted.csv) of at least 15,695,872 additional decisions. The [optimizer benchmark](evidence/pilots/overhead.json) measured median 203.891 ms without the auxiliary path, 254.545 ms with zero weight and 255.302 ms with coaching over 56 minibatches. The ~25% overhead concerns updates alone. Production PPO would normally omit the zero-weight graph. The [short](evidence/study/ledger.csv), [two extra](evidence/races/ledger.csv) and [long](evidence/length/summary/ledger.csv) ledgers distinguish optimizer work and CPU time.

From `extras/` with the project interpreter, verify the released evidence and 448 classroom controllers offline. Use the live launcher for the full test suite so it resolves the stadium artwork. No training or original full archive is required.

```sh
./run -m memory.analysis
./run -m memory.races
./run -m memory.length_scores
./run -m memory.length_scores --short
./live/run -m academy.bridge ../memory/athletes --deployed-only
./live/run -m unittest discover -s ../memory -t .. -p 'test*.py'
```

[Play](PLAY.md) · [Previous hurdles diagnosis](BOTTLENECK.md) · [Memory source and course attribution](PILOT.md)
