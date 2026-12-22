# What survived an independent recount?

This appendix preserves [PR 16 at 6434db5](https://github.com/waseem-m/the-impossible-olympics/pull/16) as a dated account. Later results belong to new cohorts. All counts in this appendix come from earlier, released development records. None come from the new 96-key panels.

## The original Academy result is reproducible

The [independent recount](recount_studies.py) starts from the [packed examinations](../academy/evidence/confirm.npz). Each of 16 seeds had seven identical initializations and a complete ledger of 12,582,912 decisions per athlete. All four paired primary estimates and their 98.75% Student intervals reproduce to the published rounding. Among sequential Academy learners, 13/16 suffered severe standing loss. This requires at least 18 of 24 successes at the original boundary, a drop of at least 12 and at most six passes at graduation.

| Schedule | Legal finishes out of 1,536 |
|---|---:|
| Direct | 100 |
| Progressive | 79 |
| Sequential Academy | 8 |
| Mixed | 35 |
| Revisit | 30 |
| No vertical lesson | 7 |
| Run first | 37 |

For sequential Academy minus Direct the estimated difference was **−5.99 percentage points** with a paired interval of −11.08 to −0.90. The four-test Holm-adjusted sign-flip value was 0.0195. This compares curriculum packages at equal total experience. Direct spent twice as much time on the full-height race. The [original estimates](../academy/evidence/summary/primary.csv) remain the primary analysis. The new courses are repeated measurements of the same athletes.

## Spring was an inherited, selected specialist

![Spring’s legal finishes fluctuate as the same training career continues.](figures/selection.png)

| Stage | Parent endpoint used here | Inputs | Additional decisions | Cumulative decisions | Additional Adam steps |
|---|---:|---:|---:|---:|---:|
| bound/six | 2,048 | 33 | 4,194,304 | 4,194,304 | 114,688 |
| runup/track | 1,024 | 99 | 2,097,152 | 6,291,456 | 49,152 |
| reserve/again | 384 | 269 | 786,432 | 7,077,888 | 18,432 |
| stride/rapid | 512 | 269 | 1,048,576 | 8,126,464 | 20,480 |
| horizon/fast | 128 | 269 | 524,288 | 8,650,752 | 6,144 |
| cadence/long | 1,792 | 413 | 7,340,032 | 15,990,784 | 86,016 |

Five parent checkpoints contribute 8,650,752 decisions. The full six historical jobs also spent 13,107,200 decisions **beyond** the inherited stopping points on branches the final actor never used. Those decisions count toward research expense. They did not train the resulting actor. Other specialist tuning and screening are additional costs. See the [parent hashes](evidence/records/ancestry.csv), [legacy ledger](../results/ledger/cost.csv) and [walkers screened](evidence/records/walkers.csv).

On **the same 144 original standard starts**, checkpoint 960 at the Academy budget finished **11/144 (7.64%)**. Historical Early at 1,280 finished **137/144 (95.14%)** after 13,893,632 decisions. Final Late at 1,792 finished **75/144 (52.08%)** after 15,990,784. The 960 snapshot is a reconstruction. All 15 original snapshots, first rollout hashes and 1,792 numeric progress rows matched the reconstruction after excluding elapsed time. That check supports the missing intermediate weights but cannot show when an unseen performance peak occurred.

A 64-wide policy with 413 rather than 64 inputs has 31,046 versus 8,710 actor mean parameters. Each Gaussian adds six trainable log spreads. On a separate historical 96-start perturbation test, frozen Spring finished 91 races intact, 51 without preview, 67 without landing context and 14 with both removed. This measures sensitivity to removing familiar readings. It cannot establish that extra observations explain the gap to Academy. The public [recount](evidence/records/recount.json) keeps these keys separate from the 144-start comparison.

## Recovery and method ranking are different questions

The [earlier rematch](https://github.com/waseem-m/the-impossible-olympics/blob/e457c87/extras/teacher/REMATCH_RESULT.md) assigned eight paired continuation seeds to a single ancestral career, each tested on 48 keys on each of two courses. Every fit used 32,768 more decisions and 384 optimizer updates. These counts are **conditional on Spring**.

| Started at Late | Standard | Shifted | Combined |
|---|---:|---:|---:|
| Controlled PPO | 189/384 | 295/384 | 484/768 |
| Copy | 363/384 | 296/384 | 659/768 |
| PPO with forward KL | 358/384 | 319/384 | 677/768 |
| PPO with PPD | 350/384 | 311/384 | 661/768 |

Comparing PPD with PPO on paired outcomes gives 243 gains and 66 losses. Standard contributes 161 and shifted 16 of the 177 **net** gains. The 90.96% figure is a course breakdown of the net effect. A direct lost-skill count requires the Early and Late outcome for each key. PPD’s two additional finishes over Copy combine 13 fewer on standard and 15 more on shifted. Ordinary KL had 16 more than PPD overall. The study supports a recovery effect in this history. It does not establish that PPD is the best mechanism or that a new skill was learned.

All 170 archived biped fits were screened by training ancestry and interface before starting the new experiment. The 15 compatible 413-input fits trace to a single root, bound/six at seed 11821. They cannot supply six independent original specialist histories. The new specialist cohort fixes the inherited recipe prospectively.

## The computing bill

The archived Memory microbenchmark contains 20 timed repetitions of 56 optimizer steps per setting. Median times were 203.891 ms without auxiliary computation, 254.545 ms with weight zero and 255.302 ms with coaching. The coaching path cost **25.2%** more than the unpadded path in this timed region. The difference versus padded control was about **0.3%**. This does not imply 25% longer end-to-end training. Simulation, state distribution, resource contention and scoring also consume time. See the [individual times](evidence/records/padded_control.json).

The archived 64 rematch fits required 2,097,152 decisions, 24,576 optimizer updates and about 1,800 measured worker CPU seconds. The historical PPO comparator also computed teacher terms at zero weight. No teacher weights are needed for deployment. Rollback itself takes no training steps. Each assisted student shares the cost of producing the specialist. For a cohort of N students, report both the per-student training cost and the cost including 13,893,632/N inherited teacher decisions. If each student had to source its own teacher, charge the full teacher career to each. The development search is additional in both cases.
