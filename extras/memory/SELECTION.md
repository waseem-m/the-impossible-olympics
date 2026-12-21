# Using the short screen

The pilot has two learners per weight. At this point both initial teachers passed all 24 balance tests. Training logs already show that the stronger penalties keep the motor means closer on stored states. No end-of-run behavioural comparisons have been made. To avoid selecting for stillness alone, use this rule before looking at them.

1. Among positive weights, keep candidates within 6 of the unassisted learner's **pooled running passes** over 48 starts at slot 60. Also require at least one running success from each learner if the plain arm achieves that.
2. Maximize the smaller of the pooled balance and running pass counts at slot 60. Break ties by their sum, then recovery at 60, then the smallest weight.
3. If nothing qualifies, investigate this failure on new pilot seeds before locking a main study. If a weight qualifies but every arm has fewer than 12 running passes overall, extend the pilot to the full running block first. Do not use exam performance to choose a teacher checkpoint.

The pilot statistic is for choosing a condition to investigate. Report its components and all candidates. Use only fresh training seeds for comparative claims.
