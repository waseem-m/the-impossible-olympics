# The athlete as its own teacher

[Literature review](LITERATURE.md) · [65 references](references.csv) · [Study order](ROADMAP.md) · [The comeback, 42 s](films/The_Comeback.mp4)

**Most useful result for class.** With the same 32,768 additional practice decisions, letting a struggling hurdler ask an earlier version of itself for actions restored standard performance while keeping much of its advantage on a second course. Eight paired practice seeds all improved. The simple regularizer belongs in the comparison. [Full rematch](REMATCH_RESULT.md)

| Goal | What the evidence supports |
|---|---|
| Retention | For the prospective comparison on independently trained students see [Memory Coach](https://github.com/waseem-m/the-impossible-olympics/tree/memory-coach/extras/memory). Replay of balance states and PPO control costs are matched there. |
| Acquisition | [Historical successes](HIGHLIGHTS.md) and [student queries](QUERIES.md) test what already exists in a learner's history. [Another athlete's labels](https://github.com/waseem-m/the-impossible-olympics/tree/hurdle-clinic/extras/clinic) are a useful positive control, with an external teacher cost. Fixed [late switches](PAST_RESULT.md) and [motor adjustments](SECOND_RESULT.md) failed their screens. |
| Improvement | The [selection failure](RELAY_RESULT.md), [faster closing student](STRIDE_RESULT.md) and [direct arithmetic control](#a-faster-finish-can-cost-you-the-race) show why a new method needs both a simpler baseline and fresh starts. |
| Consolidation | [Two commands](DUAL_RESULT.md) combine a learned stationary output and a frozen moving branch. Routing to an existing whole network remains a strong practical control. |

## A faster finish can cost you the race

[Plan](OPENING.md) · [Primary paired contrasts](evidence/open-exam/primary.csv) · [All 3,744 races](evidence/open-exam/attempts.csv.gz) · [Head to head](evidence/open-exam/comparisons.csv) · [Finish rates](evidence/open-exam/summary.csv)

The earlier winning trick, Kick, doubles a learned change in the output layer for the finish. Does that require learning? A simple control doubles the difference between two already trained **whole mean networks** at 5.504 s. It requires no new fitting. Against that control Kick won 224, lost 411, tied 35 and shared 98 failures across 768 pairings. Its signed win margin was −24.3 points (adjusted interval −44.9 to −3.5). Most of the difference came from the standard course.

The selected opening, Blend, averages the actions of both ages for four seconds, runs Early to 5.504 s, then uses Kick. It finished **725/768** against Kick's 666 and the all-race average Half's 712. Against Half it won 703 and lost 30, with a median 80 ms advantage among mutual finishes. Against Kick it won 352 and lost 409. The margin was −7.4 points (−30.3 to +15.5). Blend gained 59 finishes but failed the joint improvement criterion. The same starts are paired across eight sets of practice data. Fixed controls ran once per start and are reused across sets. Every comparison concerns **one original specialist**.

Stop this series here. Use the recovery result for self-teaching. Avoid claiming that the fitted change beats arithmetic extrapolation or that one runner dominates both speed and reliability.

## Reproduction

Run in `extras` with the project environment. The historical Spring source and stage are in [hurdle-clinic](https://github.com/waseem-m/the-impossible-olympics/tree/hurdle-clinic/extras/clinic). Set `OLYMPICS_CLINIC_EXTRAS` to its absolute `extras` directory if using separate branches. Compact student means, starts, scores and receipts are under [evidence](evidence/). Training trials and loss details are linked from the individual studies, including the [interrupted fit](REMATCH_RUN.md).

```bash
./run -m unittest discover -s teacher -p 'test_*.py'
./run -m teacher.opening_test exam
./run -m teacher.assembled audit
./run -m teacher.assembly check --paired "$OLYMPICS_CLINIC_EXTRAS/clinic/evidence/paired"
./live/run -m teacher.comeback ../teacher/films --verify
```

To render the preassigned consolidation example on demand use `./live/run -m teacher.two_commands ../results/teacher/class-demo`. Use a fresh target. The methods supplement the course's continuous PPO with attributed research extensions, including supervised imitation and policy distillation. Handoffs, action blends and direct weight controls are experimental comparisons.
