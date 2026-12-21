# Does the old student make a good teacher?

**New development experiment · 22 December 2026.** The [original Academy](../academy/README.md) observed severe balance loss in 13 of 16 students. Keep its results and selection rules fixed. This extension asks whether a controller can remember how to stand, whether that memory generalizes, and what happens when asked to keep moving. [Why the race is difficult](BOTTLENECK.md) is a distinct acquisition question.

## Student and teacher

Use the same [body, observations, rewards and tests](../academy/PROTOCOL.md) and [version 2 simulator](../academy/environment.py). The student sees a 64-component observation, including proprioception, the clock, a stay instruction and local bar measurements. It samples six Gaussian motor commands during practice. MuJoCo runs four 2 ms steps per action. The independent examiner uses clipped means without exploration. Preparation is 4 units of balance, 8 recovery, 16 running, 8 vertical jumping, 16 jumping over markers and 12 low hurdles. Race practice lasts 64 units. A bar collision, invalid flight or bad landing disqualifies a race even if the runner reaches the finish.

One unit is 98,304 decisions. Each of **16 new paired seeds, 4101–4116**, starts five students from the same weights. No outer tuning, checkpoint or teacher selection on these students. Preserve the [two-seed pilot](PILOT.md), [selection rule](SELECTION.md) and its choice separately. A late review must not see a teacher from a later lesson.

| Arm | Practice | Extra actor objective |
|---|---|---|
| Plain | Original sequential Academy | None |
| Coach | Same | Match the actor at the end of balance |
| Recent | Same | Match the actor at the beginning of the **current PPO update** on the very same old states |
| Review | Original Academy Refreshers | None. Interleave the final quarter of preparation with races. |
| Late | Move balance unit 4 to unit 124, retaining four final race units | None. Revisit just the skill we intend to protect. |

All arms keep the same total time on **each** skill, including 6,291,456 full-race decisions. Review and Late complete three early balance units. The others complete four. Compare absolute scores in all students and report initial acquisition separately. Interpret differences with Review and Late as changes of strategy, including lesson order and learning rate at each visit. Only Coach versus Plain isolates adding the fixed memory to the same schedule. Recent asks whether limiting successive changes on the same observations suffices.

## Equal work

Retain the final four stochastic balance rollouts, without filtering successes. Store only 8,192 training observations. Freeze the post-update teacher at that early boundary. No new simulator queries, exam states, real-world demonstrations, labels from the examiner, or peer weights. After unit four every arm runs exactly the same additional 64-row actor evaluation and backward path per minibatch. Plain, Review and Late multiply the extra loss by zero. Recent uses fresh detached targets before the first gradient step of every rollout. Only the teacher identity changes between Coach and Recent. Use the same independently seeded sample indices throughout. The teacher is absent from the executed student. A changed trajectory changes state visitation, episode counts, contacts and computation time.

For minibatch size 256 and 64 memory rows, minimize

```text
PPO_policy_loss + 0.5 MSE(value, return)
    + weight × mean_states[0.5 sum_motors (current_mean − teacher_mean)²]
```

All density ratios use the raw six-action draw. The memory term uses raw means. It does not penalize the value function or the exploration spread directly. Clipping the joint gradient norm can affect both. Never put old actions or returns in a PPO batch. The gradient uses [course PPO and GAE](../../finals/COURSE.md) plus a labelled [external distillation term](PILOT.md). This asks about previous-policy self-distillation. A teacher that sees the outcomes of alternative decisions belongs to a later study.

Each fit gets 384 slots of 32,768 actions, 6,144 rollouts of 16 × 128 decisions, seven epochs and 344,064 Adam steps. The first 192 rollouts have no memory term. Each remaining rollout evaluates 56 × 64 teacher rows and the same number of student rows. The critic sees the original on-policy data. Learning rate 0.00022 through halfway then linearly to 0.00004, Adam ε 0.00001, γ 0.993, λ 0.965, no advantage normalization or entropy term, no value clipping, ratio clip 0.2, gradient cap 0.5, initial action standard deviation 0.5. Check byte-identical weights before divergence, observation banks, index streams, teacher immutability, decision ledgers, saturation, gradient and timing diagnostics. Compare both zero-weight pilots with unpadded stock PPO including time. A matched training graph controls arithmetic. It does not mean that computing a zero gradient is useful deployed work.

## Tests fixed before the new comparison

1. **Primary**. Final balance pass fraction for Coach minus each of the four other arms. Standing requires spending the last 400 ms of three seconds near the mark, quiet and upright. Measure all students on the same 24 starts, 411000–411023. Average within training seed first. Use paired 98.75% Student intervals for four contrasts, familywise 95% by Bonferroni. Add 16,000 paired crossed bootstrap draws over seeds and starts, retaining the six equal reset strata by key modulo six. Exact two-sided sign randomization under a symmetric paired null, Holm adjusted. Reserve directional claims for agreement of both intervals with adjusted p < 0.05. These methods cannot turn rare events or all-zero differences into proof of equality.
2. **Retention**. Repeat the Academy loss rule on the same keys. At the end of the initial lesson require ≥18 of 24. A loss needs a decline ≥12 to ≤6. Include students who never acquired the task in the primary outcome. Distinguish leaving the zone, falling and missing the quiet posture. Show saved-state action error and test behaviour separately. Measure every preparatory skill at its exact initial boundary and at graduation. Show the balance, recovery, running and race histories, including directly before and after the targeted refresher.
3. **Transfer and cost**. Score legal finishes on 411000–411095 at graduation and comparisons on the first 24 starts through learning. Three solid 12, 22, 32 cm hurdles permuted equally at x = 6, 13, 20 m. Finish 24 m within 12 s. Include every fall and double failure. Show consecutive legal prefix, contacts and falls. Audit every legal finish for interpolation sensitivity. Test altered spacing with +3 cm on 412002–412049. Test resistance to unannounced torso pushes, and require both standing and 16 m running success at matched resets to rule out simply standing still. These probes concern behaviour, without proving internal memory erasure or preservation.
4. **Controlled learning transfer**. Copy only the actor mean at unit 64 into otherwise fresh PPO and test the effect of preparation on learning to hurdle. Plain, Coach and Recent have identical practice counts at that point. For comparable cost show Review and Late at the same age and list their previous race exposure. Add Fresh with the original random mean as a reference. Give each another 48 slots (1,572,864 decisions) at fixed rate 0.00022, new matched optimizer, critic and exploration spread 0.35, with no teacher. Use the same paired simulation and action-noise streams, examine slots 0, 16, 32, 48 on 413004–413051. Report trapezoidal area over added budget for legal fraction and prefix. This estimate excludes the earlier preparation cost, particularly relevant for Fresh.
5. **Limits**. Secondary paired 95% intervals are descriptive. An inconclusive race difference is insufficient evidence that memory is free. A new race acquisition intervention requires its own study. Keep the original grading rules, outcomes and development starts out of training. Publish all completed arms, including failures. In case of interruption archive partial runs before exact restart. No substitutions or stopping by performance.

Use key 414000 with seed 4101 for a preassigned exhibition. Any additional selected illustration must state the selection criterion. The audience may guess the outcome before seeing the complete cohort.
