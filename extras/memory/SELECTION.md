# Using the short screen

The pilot has two learners per weight. At this point both initial teachers passed all 24 balance tests. Training logs already show that the stronger penalties keep the motor means closer on stored states. No end-of-run behavioural comparisons have been made. To avoid selecting for stillness alone, use this rule before looking at them.

1. Among positive weights, keep candidates within 6 of the unassisted learner's **pooled running passes** over 48 starts at slot 60. Also require at least one running success from each learner if the plain arm achieves that.
2. Maximize the smaller of the pooled balance and running pass counts at slot 60. Break ties by their sum, then recovery at 60, then the smallest weight.
3. If nothing qualifies, investigate this failure on new pilot seeds before locking a main study. If a weight qualifies but every arm has fewer than 12 running passes overall, extend the pilot to the full running block first. Do not use exam performance to choose a teacher checkpoint.

The pilot statistic is for choosing a condition to investigate. Report its components and all candidates. Use only fresh training seeds for comparative claims.

### Triggered extension

The best running total was 3/48. All positive weights retained 48/48 balance passes. As required above, finish the actual running block at slot 84, replaying from the beginning because the published checkpoints do not contain optimizer state. Verify identical checkpoint hashes through slot 60 for every arm. Charge the replays to pilot cost. Apply rules 1–2 at slot 84 on the original pilot keys. If every weight fails the running guard or none of the policies runs on at least 12 of 48 starts at the end of the block, perform a fresh pilot before expanding. Do not change any previous verdict.

### Locked choice for 4101–4116

| Weight | Balance at 60 | Running at 60 | Balance at 84 | Recovery at 84 | Running at 84 |
|---|---:|---:|---:|---:|---:|
| 0 | 20 | 0 | 2 | 0 | 23 |
| 0.3 | 48 | 2 | 48 | 17 | 23 |
| 3 | 48 | 0 | 48 | 9 | 21 |
| 30 | 48 | 3 | 48 | 9 | 41 |

Each cell is out of 48. Every extended arm reproduced its earlier weights through slot 60. All three positive weights met the running guard at 84. **Use weight 30** for Coach and Recent in the [paired study](PROTOCOL.md). The minimum of the two pass counts was 41. Recovery was higher at 0.3. Only two underlying training seeds were screened. Treat the apparent advantage over a new task as exploratory.
