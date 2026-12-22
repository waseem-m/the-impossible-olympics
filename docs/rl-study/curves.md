[Report home](README.md) · [Methods](methods.md) · [Athletes](athletes.md) · [Study index](index.md) · [Roadmap](roadmap.md)

# Practice and performance
## Cat algorithm comparison

Mean evaluation score in metres. A round collects 1,536 decisions. Columns give rounds. These are the paired runs after separate tuning. Early random policies sometimes move slightly backward.

| Method | 0 | 64 | 128 | 256 | 384 | 512 |
|---|---|---|---|---|---|---|
| Baseline | 0.00 | 0.08 | 0.17 | 5.48 | 5.11 | 7.88 |
| MC | 0.00 | 0.13 | 0.22 | 1.48 | 5.13 | 9.06 |
| PPO | 0.00 | 0.17 | 16.18 | 29.28 | 36.73 | 40.68 |
| TD | 0.00 | -0.03 | 0.06 | 0.14 | 0.34 | 0.55 |

[Data](../../finals/generated/tables/algorithm_summary.csv) · [Individual runs](../../finals/generated/tables/algorithm_seed.csv)

## Academy learning curves

Success in percent, averaged over 16 careers per column. Every eight units add 786,432 decisions. The two large exams at 64 and 128 use 96 starts per student, other checks use 24. The formal area comparison uses the first 24 throughout. These are repeated observations of related checkpoints, so fluctuations do not count as independent replications.

| Unit | direct | ramp | academy | mix | revisit | no-up | run-first |
|---|---|---|---|---|---|---|---|
| 0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 16 | 0.0 | 0.52 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 24 | 3.12 | 0.26 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 32 | 2.34 | 0.52 | 0.0 | 0.52 | 0.0 | 0.26 | 0.0 |
| 40 | 1.3 | 1.82 | 0.26 | 0.52 | 0.0 | 0.0 | 0.0 |
| 48 | 4.43 | 2.34 | 0.0 | 1.04 | 0.0 | 0.26 | 0.0 |
| 56 | 3.91 | 3.13 | 0.0 | 0.26 | 2.34 | 0.0 | 0.0 |
| 64 | 3.52 | 1.82 | 0.07 | 0.98 | 0.52 | 0.07 | 0.07 |
| 72 | 2.08 | 1.56 | 0.0 | 0.52 | 0.0 | 0.26 | 0.0 |
| 80 | 2.6 | 4.43 | 0.0 | 0.26 | 0.52 | 0.0 | 0.0 |
| 88 | 3.91 | 2.86 | 0.0 | 1.3 | 0.78 | 0.0 | 0.26 |
| 96 | 3.39 | 3.65 | 0.0 | 1.04 | 2.6 | 0.0 | 0.26 |
| 104 | 3.65 | 5.73 | 0.52 | 1.04 | 3.39 | 0.0 | 0.52 |
| 112 | 5.21 | 4.17 | 0.52 | 1.56 | 3.39 | 0.0 | 1.3 |
| 120 | 5.73 | 3.91 | 0.26 | 2.6 | 1.82 | 0.78 | 1.56 |
| 128 | 6.51 | 5.14 | 0.52 | 2.28 | 1.95 | 0.46 | 2.41 |

The first line in the source is Direct, followed by Progressive and Sequential Academy. Use the table above if the renderer assigns different colours.

```mermaid
xychart-beta
    x-axis "Units" [0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128]
    y-axis "Legal finishes (%)" 0 --> 7
    line [0.0, 0.0, 0.0, 3.12, 2.34, 1.3, 4.43, 3.91, 3.52, 2.08, 2.6, 3.91, 3.39, 3.65, 5.21, 5.73, 6.51]
    line [0.0, 0.0, 0.52, 0.26, 0.52, 1.82, 2.34, 3.13, 1.82, 1.56, 4.43, 2.86, 3.65, 5.73, 4.17, 3.91, 5.14]
    line [0.0, 0.0, 0.0, 0.0, 0.0, 0.26, 0.0, 0.0, 0.07, 0.0, 0.0, 0.0, 0.0, 0.52, 0.52, 0.26, 0.52]
```

## All 112 graduation scores

Legal finishes out of 96 per cell. Rows pair training starts. A best final seed is the largest cell in a column. It does not identify the best checkpoint throughout training.

| Seed | direct | ramp | academy | mix | revisit | no-up | run-first |
|---|---|---|---|---|---|---|---|
| 3301 | 0 | 8 | 0 | 0 | 13 | 0 | 0 |
| 3302 | 3 | 5 | 0 | 1 | 0 | 2 | 1 |
| 3303 | 1 | 0 | 0 | 6 | 0 | 0 | 0 |
| 3304 | 0 | 16 | 0 | 0 | 0 | 0 | 0 |
| 3305 | 10 | 5 | 0 | 1 | 0 | 0 | 0 |
| 3306 | 18 | 11 | 0 | 9 | 0 | 0 | 0 |
| 3307 | 0 | 0 | 0 | 0 | 4 | 0 | 14 |
| 3308 | 6 | 5 | 0 | 0 | 0 | 0 | 3 |
| 3309 | 19 | 1 | 0 | 0 | 6 | 0 | 0 |
| 3310 | 0 | 13 | 4 | 0 | 0 | 0 | 13 |
| 3311 | 15 | 0 | 4 | 3 | 0 | 0 | 5 |
| 3312 | 12 | 13 | 0 | 0 | 0 | 0 | 1 |
| 3313 | 7 | 1 | 0 | 9 | 7 | 0 | 0 |
| 3314 | 9 | 1 | 0 | 0 | 0 | 5 | 0 |
| 3315 | 0 | 0 | 0 | 1 | 0 | 0 | 0 |
| 3316 | 0 | 0 | 0 | 5 | 0 | 0 | 0 |

## Final profiles

Within-seed counts are out of 96. SD is the sample standard deviation across training seeds in percentage points. Transfer columns each use 16 × 48.

| Arm | Total /1,536 | Best /96 | SD | Shifted /768 | 20 s flat /768 | 80 m /768 |
|---|---|---|---|---|---|---|
| direct | 100 | 19 | 7.14 | 13 | 186 | 0 |
| ramp | 79 | 16 | 5.81 | 3 | 135 | 0 |
| academy | 8 | 4 | 1.42 | 0 | 172 | 0 |
| mix | 35 | 9 | 3.39 | 9 | 124 | 0 |
| revisit | 30 | 13 | 3.93 | 3 | 97 | 0 |
| no-up | 7 | 5 | 1.37 | 1 | 128 | 0 |
| run-first | 37 | 14 | 4.78 | 3 | 27 | 0 |

[Score cells](../../extras/academy/evidence/summary/cells.csv) · [Training ledger](../../extras/academy/evidence/confirm-ledger.csv)

These fits used 1,409,286,144 decisions and 200.7 summed worker hours, excluding pilots, grading and restarts. Median worker minutes per arm in the order above were 104.5, 114.1, 113.7, 109.5, 107.7, 112.5, 110.0. Workers ran in parallel.

## Fresh students

All seven strategies in a row shared their initial parameters. The 16 rows are independent training blocks. Each entry counts legal finishes on 96 common development starts at 12,582,912 decisions. This is the completed follow-up to the [interim notebook](interim.md). The original Academy above used different seeds. Keep both cohorts.

| Seed | Plain | Coach | Recent | Review | Late | Direct | Progressive |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4101 | 0 | 74 | 0 | 6 | 2 | 51 | 8 |
| 4102 | 0 | 27 | 0 | 5 | 0 | 3 | 2 |
| 4103 | 0 | 1 | 0 | 0 | 0 | 2 | 0 |
| 4104 | 0 | 0 | 0 | 2 | 2 | 1 | 0 |
| 4105 | 0 | 4 | 1 | 0 | 0 | 14 | 0 |
| 4106 | 0 | 2 | 0 | 0 | 0 | 0 | 82 |
| 4107 | 0 | 7 | 4 | 0 | 0 | 2 | 1 |
| 4108 | 0 | 31 | 0 | 47 | 50 | 17 | 10 |
| 4109 | 0 | 1 | 0 | 0 | 0 | 4 | 1 |
| 4110 | 3 | 17 | 5 | 0 | 0 | 7 | 3 |
| 4111 | 0 | 54 | 0 | 0 | 0 | 15 | 75 |
| 4112 | 0 | 0 | 0 | 0 | 0 | 90 | 38 |
| 4113 | 4 | 2 | 27 | 0 | 0 | 64 | 8 |
| 4114 | 1 | 11 | 7 | 0 | 0 | 3 | 51 |
| 4115 | 0 | 0 | 0 | 0 | 0 | 1 | 4 |
| 4116 | 0 | 8 | 2 | 5 | 17 | 2 | 14 |
| Total /1,536 | 8 | 239 | 46 | 65 | 71 | 276 | 297 |

![Progress on standard hurdles versus all practice and full race exposure, with the final spread across seeds](figures/race.png)

**How to read the curves.** Each unit uses 98,304 decisions. A race after 64 units costs 6,291,456 decisions. For Direct all 64 are full-height units. The standing students may only now begin that race. Direct at unit 64 passed 5.73% on the 96 keys, Coach at 128 passed 15.56%. That comparison charges Coach twice as much practice. When both have spent 128, Direct is at 17.97%. The secondary exposure analysis and the two primary fixed-cost contrasts answer different questions.

For the [area and persistence results](results.md#memory-coach-at-the-cutoff) use 24 keys, sampled every eight units and at the additional registered lesson checks. Connect adjacent proportions linearly, sum area and divide by 128. A racer good throughout the second half will score better than one with a late spike, even at the same final score. [Data by seed, age and exposure](https://github.com/waseem-m/the-impossible-olympics/blob/3d662155909ea06754a31420622571ce1397fd9e/extras/memory/evidence/races/summary/curves.csv) · [Individual standings](https://github.com/waseem-m/the-impossible-olympics/blob/3d662155909ea06754a31420622571ce1397fd9e/extras/memory/evidence/races/summary/endpoints.csv).

### Does the actor carry the skill?

Now copy only each student's mean-action network at unit 64. Give it a new critic, optimizer and exploration scale. Remove the teacher and add 48 slots of ordinary race PPO (1,572,864 decisions). Fresh begins at random. Each cell averages 16 seeds on 48 starts per seed. A slot is a third of a unit. The last column averages across the whole restart, including intermediate checks.

| Source | Slot 0 | 16 | 32 | 48 | Area |
|---|---:|---:|---:|---:|---:|
| Plain | 0.00% | 0.00% | 0.00% | 0.65% | 0.11% |
| Coach | 4.95% | 0.65% | 2.99% | 1.95% | 2.37% |
| Recent | 0.26% | 0.39% | 0.65% | 1.95% | 0.72% |
| Review | 0.39% | 0.00% | 1.43% | 0.91% | 0.69% |
| Late | 1.56% | 0.13% | 6.25% | 3.12% | 2.91% |
| Direct | 5.21% | 5.47% | 6.77% | 6.77% | 6.08% |
| Progressive | 17.45% | 9.37% | 10.55% | 11.20% | 11.41% |
| Fresh | 0.00% | 0.00% | 0.00% | 1.56% | 0.26% |

![Restart learning curves for the seven sources and Fresh](figures/transfer.png)

The coached actor began ahead of Fresh but retained little of that head start. Progressive began with the highest rate, then fell back. This test changes how learning continues. It cannot tell which of exploration, critic reset, objective change or optimizer history matters. Count all previous practice for every inherited actor. [Restart archive](https://github.com/waseem-m/the-impossible-olympics/blob/3d662155909ea06754a31420622571ce1397fd9e/extras/memory/evidence/races/summary/transfer.csv).

## Twice the budget

The first four blocks were allocated before grading. Each extended run **began again** and used 25,165,824 decisions with a retimed learning rate. Plain and Coach spend the additional 128 units on full-height racing. Their stretch variants double every lesson. Direct practises the race throughout. Progressive doubles each stage.

Short and the four numbered columns count standard passes out of 384 (four seeds × 96). Short uses the same four training seeds at ordinary graduation. The next column lists each extended graduate out of 96, ordered 4101 to 4104. The altered course has 192 opportunities. Area uses the 24-key learning checks across the 256 units.

| Schedule | Short | 64 | 128 | 192 | 256 | Individual at 256 | Altered | Area |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| Direct | 57 | 8 | 5 | 6 | 7 | 2, 1, 3, 1 | 0 | 2.08% |
| Progressive | 10 | 7 | 5 | 9 | 7 | 4, 1, 1, 1 | 1 | 0.85% |
| Plain | 0 | 0 | 0 | 0 | 2 | 0, 2, 0, 0 | 0 | 0.07% |
| Plain · stretch | 0 | 0 | 0 | 0 | 0 | 0, 0, 0, 0 | 0 | 0.00% |
| Coach | 102 | 13 | 54 | 116 | 101 | 37, 60, 4, 0 | 12 | 11.78% |
| Coach · stretch | 102 | 0 | 0 | 0 | 10 | 6, 0, 4, 0 | 0 | 0.29% |

![Four matched histories show why one extra-long career cannot stand for a recipe](figures/long.png)

Coaching with extra race time went from 102 to 101 pooled finishes. That hides 4101 moving from 74 to 37 and 4102 from 27 to 60. Stretching every lesson instead yielded 10. The estimated stretch cost versus extra racing was 23.70 percentage points, with a descriptive interval allowing both a 71.46-point cost and a 24.06-point benefit. Earlier mastery, longer preparation and eventual performance can move separately. These four cases do not settle the effect of more time across the population.

[All checkpoints](https://github.com/waseem-m/the-impossible-olympics/blob/3d662155909ea06754a31420622571ce1397fd9e/extras/memory/evidence/length/summary/major.csv) · [Altered course and lesson scores](https://github.com/waseem-m/the-impossible-olympics/blob/3d662155909ea06754a31420622571ce1397fd9e/extras/memory/evidence/length/summary/cells.csv) · [Time to success and areas](https://github.com/waseem-m/the-impossible-olympics/blob/3d662155909ea06754a31420622571ce1397fd9e/extras/memory/evidence/length/summary/efficiency.csv) · [Planned comparisons](https://github.com/waseem-m/the-impossible-olympics/blob/3d662155909ea06754a31420622571ce1397fd9e/extras/memory/LONGER.md) · [Independent examination](common.md)
