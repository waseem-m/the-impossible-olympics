# The old athlete makes a good coach

**Spring · eight practice seeds · two courses · one original career**
[Locked comparison](REMATCH.md) · [Prior screen](SPRINT.md) · [Each result](evidence/rematch-exam/attempts.csv.gz) · [Each practice seed](evidence/rematch-exam/by_seed.csv) · [Reliability](evidence/rematch-exam/summary.csv) · [Head to head](evidence/rematch-exam/comparisons.csv) · [Intervals](evidence/rematch-exam/primary.csv)

Spring changed specialties as training continued. The early checkpoint was excellent on standard hurdles. The later one gave up almost half its standard finishes but cleared more of the higher, respaced course. Can Spring use both ages?

After the decline, **32,768 more commands of PPO recovered very little**. Ask the earlier policy what it would do in the later student's current situation and the picture changes. Copying alone raised legal finishes by 22.8 percentage points over continued PPO. The version with a reward signal and proximal distillation gained 23.0 points. Both improved in every paired seed.

![Spring finishes more races with its earlier policy as a teacher. All eight paired practice seeds improve with copying or PPD.](figures/rematch.png)

## Reliability

Each player must clear all three solid hurdles without contact, land under control and finish 24 m in 12 seconds. Each course uses the same 48 fresh reset keys across all players. Every row with extra training includes all eight practice seeds. The two frozen checkpoints each raced 96 times in total. Their results can be paired with multiple challengers without creating new independent evidence.

| Start | New practice | Standard | Higher and respaced | Both |
|---|---|---:|---:|---:|
| Early | None | 45/48 | 28/48 | 76.0% |
| Late | None | 24/48 | 36/48 | 62.5% |
| Late | PPO | 189/384 | 295/384 | 63.0% |
| Late | Copy | 363/384 | 296/384 | 85.8% |
| Late | PPO + ordinary KL | 358/384 | 319/384 | **88.2%** |
| Late | PPO + PPD | 350/384 | 311/384 | 86.1% |
| Early | PPO | 336/384 | 292/384 | 81.8% |
| Early | Copy | 360/384 | 224/384 | 76.0% |
| Early | PPO + ordinary KL | 357/384 | 294/384 | 84.8% |
| Early | PPO + PPD | 366/384 | 300/384 | 86.7% |

Copy from Late restored the standard performance while retaining most of Late's other advantage. PPD from Late gave up 13 standard finishes to Copy and gained 15 on the harder track. Ordinary KL anchoring gave the largest observed pooled count, 677/768. The evidence does **not** distinguish a special advantage of ratio weighting. All three strategies ended above the free alternative of deploying Early again. Only the comparison with conventional extra PPO was a primary recovery test.

| Predeclared contrast | Effect | Paired 98.33% interval | Favourable seeds |
|---|---:|---:|---:|
| Late + Copy vs Late + PPO, legal rate | +22.79 pp | +11.72 to +34.77 pp | 8/8 |
| Late + PPD vs Late + PPO, legal rate | +23.05 pp | +12.76 to +33.85 pp | 8/8 |
| Early + PPD vs Early, mean race score | +0.137 | −0.048 to +0.306 | 7/8 |

The 24,000 paired draws resampled practice seeds and reset keys independently and retained both courses per key. These are descriptive intervals conditional on one pretraining history. A new practice seed changes both optimization and the new training poses. It cannot produce another independent history.

## Does a better completion record mean faster running?

Starting from Early, PPD raised overall legal completion by **10.68 points** relative to simply deploying Early. On the two courses in order, it finished 6 and 76 additional times across the repeated pairings. In racing, a single legal run wins. When both succeed we award the win to the faster athlete using native 2 ms ticks. An equal time or double failure scores 0. The score is wins minus losses divided by all starts.

| Challenger vs frozen Early | Wins | Losses | Same time | Both failed | Mean time difference when both legal |
|---|---:|---:|---:|---:|---:|
| Early + PPO | 364 | 343 | 4 | 57 | +33.5 ms on 501 |
| Early + PPD | 413 | 308 | 2 | 45 | +5.2 ms on 527 |
| Late + Copy | 382 | 337 | 4 | 45 | +11.9 ms on 520 |
| Late + ordinary KL | 419 | 309 | 4 | 36 | +37.4 ms on 529 |
| Late + PPD | 381 | 339 | 4 | 44 | +39.4 ms on 521 |

The pooled Early + PPD advantage of 105 wins splits into **82** from different legal status and **23** from time among jointly legal finishes (274 faster, 251 slower). It was 4.4 ms faster on average in the standard subset and 23.2 ms slower on the shifted subset. The pooled median difference was −6 ms. The net interval includes zero, so the primary test does not establish a race win improvement. For a separate test of improving speed, see the [last stride](STRIDE_RESULT.md).

## Why didn't Copy become an exact rewind?

Only the student's states are queried. The student adjusts its own raw Gaussian actions toward the frozen earlier distribution. Finite training leaves differences, and small actions can change which foot strikes a bar. The final practice rollout's mean forward KL from Early was 2.296 with extra PPO from Late, 0.030 with Copy, 0.089 with ordinary KL and 0.101 with PPD. These measure different paths through the simulator. They cannot show that a specific residual caused success. A strict implementation control worked as intended. Starting Copy from the unchanged Early reproduced its actor exactly and tied every race.

The unchanged PPO loss and continuous control use course methods. [Spigler's PPD](https://spigler.net/giacomo/files/spigler_tmlr25.pdf) is an external extension. We test a past-self variant. Its penalty multiplies the raw forward KL by half the differentiable PPO probability ratio floored at 0.84. Ordinary KL omits that ratio. Copy uses the KL alone as the actor loss. The critic is independent and still trained. See the [precise objectives](SPRINT.md) and [implementation](proximal.py).

## Costs and replay

* 64 new fits from two existing ages, 2,097,152 additional environment decisions, 12,582,912 total guide evaluations on minibatch examples and 384 gradient steps per fit. All arms compute the guide, including zero-weight controls. The existing late actor already cost 2,097,152 more decisions than Early.
* The [training ledger](evidence/rematch/receipt.json) records 1,800 process seconds for successful fits. [Failed launcher overhead](REMATCH_RUN.md) is separate. The [6,336 development exams](evidence/rematch-exam/receipt.json) used 5,596,882 native steps and 4,625 process seconds. Elapsed times reflect concurrent studies.
* All action laws, practice diagnostics and results are retained. From `extras/` with the specialist source available, run the following checks. To regenerate all examinations use a new directory and `./run -m teacher.rematch_scores --grade --dest results/teacher/rematch-repeat --workers 3`.

```sh
./run -m teacher.rematch audit
./run -m teacher.rematch_scores
./run -m teacher.rematch_figure
```
