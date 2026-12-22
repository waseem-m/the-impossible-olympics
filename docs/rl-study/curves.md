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
