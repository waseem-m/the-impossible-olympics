# Can a losing athlete learn from good moments?

**Stage B · exploratory, 22 December 2026.** Use [the archive](ARCHIVE.md) and no external teachers, exam data or other athletes. Four individual careers, two paired training seeds, 24 simulator starts repeated at nine race checkpoints each. Counts are from the **training** resets.

| Student | Legal finishes in 216 attempts | Consecutive legal bars | Legal-clip actions | Selected unit | Finish count at that unit / 24 |
|---|---:|---:|---:|---:|---:|
| Academy 3301 | 1 | 72 | 10,643 | 128 | 1 |
| Academy 3302 | 0 | 68 | 10,944 | 128 | 0 |
| Refreshers 3301 | 35 | 288 | 40,538 | 112 | 9 |
| Refreshers 3302 | 0 | 6 | 1,242 | 80 | 0 |

The second seed for each schedule gives no whole-race demonstration but at least one useful fragment. Refreshers 3301 gives a stress test for **improvement** over an already useful checkpoint. Selection itself can correct regression. A student must also beat the selected actor to support a claim that *learning* added something.

## A small paired screen

Keep the identical 64–64–64–6 mean network. Start updates at graduation. Take 1,024 Adam steps of 256 observation/command pairs at rate 0.0002, epsilon 0.00001, gradient norm cap 1, with replacement. Use the same random quantiles per career and update for corresponding draws. Minimize mean squared error of raw predictions except that already-correct saturated labels incur no cost for further saturation in the same direction. This is supervised action regression to one's own earlier executions. No value update or PPO step. The following named conditions get equal minibatch and update counts.

| Condition | Training distribution |
|---|---|
| Archive | All race actions, including failures |
| Best | All actions from the selected age |
| Winners | Complete legal races only, where available |
| Highlights | All actions marked as consecutive legal jump clips |
| Blend | Half selected age, half highlights |
| School | Half selected age, the remainder split between standing, recovery and running |
| School + highlights | As School but replace half its race examples by highlights |

In either mixed condition allocate 42, 43 and 43 examples to standing, recovery and running. Use *all* actions from their lesson ends. No selecting exam winners. Include **unchanged graduation** and **checkpoint rollback** without fitting. If Winners is empty, record it as unavailable and deploy graduation at zero cost for any full-roster comparison. No rescue by borrowing a classmate's success.

Test on new development starts 431000–431031 for the race and 431100–431115 per earlier command. Use final students, plus the actor after 256 updates as an early diagnostic on the race only. Report legal passes, prefixes before a mistake, touches, falls and successful time. Use the same 2 ms referee. Report earlier abilities separately against graduation and each skill's own lesson-end policy on these new starts. A collapse in one skill cannot be hidden inside an overall score. Confirm geometry independently at the first race start and sweep the successful tracks. Charge collection, minibatches and evaluation separately.

Screen for improvements in individual careers, especially when whole-race demonstrations are missing. With two training seeds, even an impressive score leads to a new experiment. An ineffective or harmful fit merits diagnosing coverage and compounding error before spending more on regression. In particular, supervision on a past teacher's path can break when the student's own path diverges.

[Self-imitation learning](https://proceedings.mlr.press/v80/oh18b.html) uses a positive advantage relative to the current value function. Our filter uses verified physical events and does not estimate that advantage. [Policy distillation](https://arxiv.org/abs/1511.06295) and [DAgger](https://proceedings.mlr.press/v15/ross11a.html) motivate compression and the distribution-shift question. These are external research extensions to the original course PPO careers.
