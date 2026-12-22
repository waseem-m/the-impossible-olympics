# The last two strides

**Stage E · self-improvement screen, 22 December.** Stage D revealed a phase change. Both ages came from Spring's own career. On the same 24 standard **training** starts, Early to Late after two seconds finished **1/24**. The reverse finished **24/24**. With the handoff at the first decision at or after 5.5 s (5.504 s), Early to Late had exactly the same total passes as Early on both courses. Across both, it won 40, lost one and shared seven disqualifications against Early. These are comparisons within the [training library](evidence/relay/summary.csv). Results can reflect chance and repeated selection. Moving the switch earlier changes how the feet reach the next bar.

The best cheap **reliability** alternative in that library is a half-and-half blend with 45/48 legal finishes. The best paired **speed** alternative by net wins against Early is the late handoff above. The fastest legal alternative selected separately for each training start beat Early 48/48. A selector that already knows the finish times cannot race. Can a single network learn from those decisions?

## One collection, several uses

Freeze the 528 Stage D training attempts. The 465,295 policy decisions on the two training courses include every failure. Both ages and all nine mixtures or handoffs used identical resets and the 413 measurements. Count the original lineage, alternative attempts, teacher selection and gradient costs separately. Selection uses the entire outcome of each attempt. No exam trajectories enter this dataset.

All students start from **Early**. Each takes 1,024 Adam steps of 256 pairs. Sample the 48 course/reset pairs uniformly, then a path within the allowed set and a uniform time within it, using matched random quantiles. Use one CPU-generated index stream (seed 86422). Adam epsilon 0.00001, per-actor gradient norm limit 1. Minimize the same saturation-aware motor loss as the [archive study](HIGHLIGHTS.md). The target is always the **executed** command. Fit independently in one GPU batch where possible. Keep full 413–64–64–6 networks, no new input, no hidden training rewards.

| Student | Which path supplies its labels? |
|---|---|
| All | One of all eleven, uniformly, ignoring outcomes |
| Legal | Uniform among all legal attempts |
| Fastest | The fastest legal attempt, first in the Stage D listing on exact ties |
| Blend | Always the 50% mixture, even on its failures |
| Closing | Always the 5.504 s handoff, even on its failures |

Use the original Early path if a training start has no winner, and report how often that was needed. Train the whole mean at 0.00002. In addition, test two **conditional readouts**, one trained on Closing, one on Fastest. Retain Early's two hidden layers and moving output exactly. Add a 390-parameter output copy, activated from the same 5.504 s threshold in the existing 12 s clock. Initialize it from Early. Train just the copy at 0.0002, using the same sampled examples as its whole-network counterpart. Before the switch the student emits Early's exact action by construction. Samples from that period still count toward the budget and provide zero gradient. A successful last stride is a narrowly **conditional** improvement. This is not a general solution to full-race credit assignment.

## Evaluation before any expansion

Use the final actors, with no outside teacher, on **434004–434027** on both courses. Compare to Early, Late, the strongest two cheap controls, and both directions at 2 s. Check the last-stride readouts preserve every pre-switch pose and command. Verify the native verdicts, including landing and interpolation. Use simultaneous actions from the two independent actors only in explicitly labelled mixture references. Report wins, losses, ties, double failures, legal finishes, speed conditional on legal finishes, the time difference on jointly legal pairs and the frequency of landing versus contact failures. Also compare the learning conditions directly. No selection on an isolated best-looking start.

Advance a student if it wins more than it loses against Early and loses no more than one legal completion on either course, or gains at least three pooled legal finishes while keeping at least as many wins as losses. Prioritize a whole network and a readout separately by net wins, then passes, then the published order. Retain the **strongest cheap alternative** on each endpoint even if it beats every student. Confirmation requires fresh training resets and fresh grading resets. A model matching a two-policy solution with only one set of hidden layers can still be useful compression. Only a gain beyond a strong deployable reference supports a stronger improvement claim. A fall in the first half of a race cannot be fixed by a controller that is allowed to act only at the end.
