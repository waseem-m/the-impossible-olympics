# How to read the experimental history

Start with the [finished study](../README.md) for the results or [the worked example](../DATA.md) for the arithmetic. This directory preserves the decisions as they were made. In particular, the original [competition proposal](IMPOSSIBLE_OLYMPICS_PLAN.md) and [four-algorithm proposal](ALGORITHM_COMPARISON_PLAN.md) were written before this build. Their future tense, old project paths and pilot estimates refer to that period. The original course PDFs live in the context package. For links and the current method boundary see the [course audit](../COURSE.md).

## Decisions and the evidence they govern

| When | Decision | Where to check |
|---|---|---|
| Before training | Use the 12.8 s task, pure displacement and fixed training budgets. Match Atlas and Jolt at each decision. Keep the separate algorithm search on its own seeds. | [Rules](DECISIONS.md), [machine-readable lock](lock.json) |
| After tuning, before main tests | Use one shared PPO setting across the three runners. Use method-specific choices for the algorithm comparison. Retain every final policy. | [Main choice](STUDY_CHOICE.md), [algorithm choices](COMPARISON_CHOICE.md), both selection checksum files |
| After the first study | Check public tasks, physical inputs and noise. Change individual PPO settings and allow the Monte Carlo methods a wider rate range. | [Diagnostics](DIAGNOSTICS.md), [gauges](GAUGES.md), [exploration](EXPLORATION.md), [variance](VARIANCE.md), [PPO](PPO_COMPONENTS.md), [rates](MC_EXTENSION.md) |
| After the positive rear-drive pattern | Set a rule before training 16 new pairs. Later, to understand the discrepancy, reuse the two sets of starts across cohorts. | [Replication rule](REPEAT_MOTOR.md), [timings](motor.json), [reused starts](BANK_CHECK.md) |
| After finding an inverted runner | Select one case to illustrate the problem. Test reward changes on eight separate triplets, with no change to competition scoring. | [Posture](POSTURE.md), [reward design](CREDIT_TRIAL.md) |
| Separate biped task | Define finish and gait criteria, investigate representation, rate, step rewards and upright bonuses. Select by validation, lock one policy and test it. | [Problem](WALKER.md), [steps](STEPS.md), [stability](STABILITY.md), [upright](UPRIGHT.md), [time windows](WINDOWS.md), [selection](WALKER_SELECTION.md) |
| Biped checks | Separate deployment reliability, physical sensitivity and public-task scores from the repeatability of the training recipe. | [Reliability](RELIABILITY.md), [grip](FOOT_GRIP.md), [transfer](WALKER_TRANSFER.md), [paired training](WALKER_REPLICATION.md) |
| Separate exhibition | Train on a 20 s clock, then run longer continuous demonstrations with the same weights. | [Live rules](LIVE.md), [duration checks](LENGTHS.md) |

The code history is preserved locally in the Research package. It records the order of decisions and subsequent changes. It provides no external timestamp or guarantee of preregistration. Races shown to the audience, tuning scores, selected examples and pooled summaries all have different meanings. The unit of repetition for a training effect is a training seed.
