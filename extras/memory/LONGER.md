# Did we ring the bell too soon?

**Separate exploratory budget test, 22 December.** Leave the [five-arm retention experiment](PROTOCOL.md), [two new race controls](EXTENSION.md), weights, scores and hypotheses intact. It is still early in their training. The earlier Academy had 16/16 students reach the balance threshold, but none mastered the moving-jump or low-bar test. The [new replay of old students](https://github.com/waseem-m/the-impossible-olympics/tree/hurdle-clinic/extras/clinic) also found a strong earlier Refreshers checkpoint. More practice might help, have little effect, or undo progress.

## Spending twice the budget

Use 256 units per athlete, each 98,304 decisions. In each paired training seed all six schedules get **25,165,824 decisions** and 688,128 optimizer steps. Use the same 64 measurements, rewards, teaching strength, version 2 simulator, PPO and lesson definitions. Every seed starts all six schedules from exactly the same weights. We count all decisions, including falls. No pass gates or substitutions.

| Schedule | Preparation | Full race | Reason |
|---|---:|---:|---|
| Direct | 0 | 256 | What can all that practice buy on the task itself? |
| Progressive ×2 | 64 low + 64 medium | 128 | Double every height stage |
| Plain | Original 64 | 192 | Spend the extra time racing |
| Plain ×2 | Doubled 128 | 128 | Double every lesson |
| Coach | Original 64 | 192 | Keep the original early teacher |
| Coach ×2 | Doubled 128 | 128 | Teach from the longer balance lesson |

The original sequence spends 4, 8, 16, 8, 16 and 12 units on balance, recovery, flat running, vertical jumps, moving jumps and low obstacles. Double each duration without changing the order in the ×2 Academy schedules. The two Coach arms retain the same 8,192 states from the end of their own balance block, freeze their own mean policy there and apply weight 30 thereafter. Their paired Plain controls do identical auxiliary work at weight zero. Direct and Progressive make zero-weight calculations on their own data. From unit four to eight, long preparation has no teacher yet. Use the current detached actor and current training states for those zero-weight calls. Verify that this padding gives the same policy as ordinary PPO. All schedules then have the same number of extra forward and backward rows, with different amounts of **effective** coaching. No examiner input or specialist data.

Hold the rate at 0.00022 through unit 128 and taper linearly to 0.00004 at unit 256 for all schedules. This common calendar controls the rate at a given age. It differs from 128-unit runs after unit 64, so the old and new final results compare two time budgets with proportionally stretched annealing. Within each new run we can also examine what happens as the same policy continues training. These are new runs from initialization. No old weights are resumed.

## What would explain the difference?

1. **Acquisition during each lesson.** On 24 paired test starts record halfway and end scores. In a doubled lesson compare the end of the usual duration with the second half, holding earlier lessons fixed. Compare both with the short lesson's endpoint. Record mastery at 18/24 and whether the skill survives to graduation. Later lessons start from different students. Improved early standing does not imply improved jumping.
2. **Where should the extra time go?** At unit 192 compare 128 preparation + 64 race with 64 preparation + 128 race. At unit 256 compare 128 + 128 with 64 + 192. Make both comparisons with and without the teacher, and compare against Direct and Progressive on the same age and starts. The first test allocates 64 extra units to one phase or the other. The second is a doubled whole career.
3. **Equal race exposure.** Show legal finishes, consecutive legal jumps, touches, falls and legal time after 64 and 128 units of full height racing for all six schedules. Total experience, learning rate, action spread and exposure to the teacher can differ. A useful head start and an overall win are different findings.
4. **Whole curve.** Score the first 24 common starts every 16 units, plus exact changes of stage. Use trapezoidal area on this common grid and report time to first success and sustained 25% success. At units 64, 128, 192 and 256 use all 96 starts. Keep all failures. Repeat the six earlier exams and changed course at graduation. Include the spread of stochastic actions at the boundaries as a diagnostic. Never choose checkpoints using these results.

Use the same paired development tests as the 128-unit comparison (411000–411095, shifted 412002–412049). Fix seeds **4101–4104**, chosen by index while the main study is still training. Budget for two further pairs, **4105 and 4106 together**, only if measured aggregate training throughput from 01:00 to 03:00 UTC reaches 1.05 slots/s for the concurrent original, field and long schedules and remaining disk exceeds 20 GiB. Record the decision before grading. This resource rule uses no exam or training scores. No stopping by performance. Use all complete paired blocks and show the individual seeds. These few training seeds make this a diagnostic, with descriptive paired intervals and no confirmatory superiority claims. Reusing initializations across budgets does not create independent extra seeds. Keep earlier comparisons separately visible.

The course Gaussian PPO and the explicitly attributed [external self-distillation term](PILOT.md) are unchanged. Duration and measurement are experimental design. The experiment can diagnose whether this particular doubling helps. Failure to improve does not imply convergence or exclude a different curriculum, reward or policy family.

### Earlier evidence and the resource check

The [last sampled interval of each original lesson](evidence/earlier-lessons.csv) uses the same 24 resets within all 16 students. Flat-running passes rose from 59 to 125 and vertical-jump passes from 49 to 107 in the last four units. The gains came from five and six students respectively. The paired descriptive intervals both span zero. Moving jumps went from seven passes to five in four units. Low bars went from eight to five in eight units. The 384 trials per check are clustered by student. These endpoints motivated a duration test and do not themselves identify the effect of extra practice.

For the capacity decision count fully logged 32,768-decision slots ending in the two-hour window, using the first positive snapshot time per worker and the trainer's monotonic elapsed times. Include the training runs in `study/`, `field/` and `long/` only. The numerator excludes short checks, other branches, unfinished slots and grading. The absolute threshold is 7,560 completed slots. Once the cohort is fixed, a reproduction should use the recorded seed list irrespective of its hardware.
