# RL engineering reassessment through PR #33

**Decision requested.** Review the experiments in [the proposed plan](plan.md) before authorizing implementation. This is a read-only audit through `9e397be`. The locked Tier 1 studies, PRs #26–33, specialist lineage and raw run archives remain distinct sources of evidence.

## Executive summary

1. **Close the missing long-horizon comparison.** Both λ=.995 cells, four careers, stopped at 900k while the .950 careers reached 9M. The 675k and 900k archive hashes match for all four. Exact replay remains to be tested before continuing. Complete the matched 3M block first and preserve the option to reach 9M. [Optimization plan](optimization.md#a-complete-the-missing-long-factorial)
2. **Make the Biped faster without giving up a reliable gait.** Use the frozen long specialist and Leap as different benchmarks. The long specialist averaged 87.98 m and survived 95/96 in the athlete audit. Leap survived 96/96 at 73.20 m. Learn where the observed pace is lost before changing the recipe. Test joint-target control against direct commands at the same period, then use speed-conditioned race training or protected refinement depending on what limits performance. The prior narrow residual, economy and launch-only experiments are evidence about their actuator authority, objective and starting policy. [Athlete audit](../../athlete-audit/README.md#which-checkpoints-to-build-on) · [PR #33](../athlete-refinement-session.md)
3. **Train the transitions that are currently missing.** The strongest evidence for the second hurdle points to approach and landing failures, with meaningful roles for both contact and cues. Give PPO matched access to verified approach and post-landing states while keeping full-race practice, then compare against a fixed and yoked control. For changing physics, preserve the clean gait and separate training coverage from sensing. Start with informed adaptation and a controlled onset/severity schedule. Investigate hidden-law inference only when differences in motor responses justify it. [Bottleneck experiments](../../rl-study/experiments.md#where-does-the-hurdle-sequence-break) · [Frozen diagnostics](../extension-results.md#frozen-diagnostics--where-control-and-legality-break-down)
4. **Treat checkpoint choice as part of the training recipe.** At the longer B hurdle endpoint Wide and WideShort scored 174 and 185 out of 288. With equal selection opportunities and independent assessment, selected checkpoints scored 214 and 216. Higher Earth discount produced capable finishers from fresh training, while the 3M→9M pair redistributed finishes across seeds. Native-noise Leap lost 33.58 m while almost entirely preserving completion. Report fixed age, learning curve and a frozen selection rule. Adding updates is valuable when it improves the target curve or resolves uncertainty. [PR #33 matched endpoints](../refinement-evidence/fixed-endpoint-review.csv)
5. **Keep PPO as the main controlled baseline.** The evidence supports the tested PPO recipe against the tested MC and TD alternatives. It gives no broad algorithm ranking or reason to retune every PPO knob. Current best bets change the motor interface, training states or protection mechanism with PPO held constant. SAC/TD3 merit a later fair comparison when simulator sample efficiency is the central question. [Algorithm and engineering audit](audit.md) · [Primary sources and practical takeaways](literature.md)

## Read this in order

- [Coverage matrix](coverage.md) indexes tested configurations, ages and remaining alternatives. The [decision register](decisions.md) separates original reasoning, theory, external studies, empirical evidence and defaults.
- [Engineering decisions and experiment audit](audit.md) distinguishes documented motivations, retrospective interpretation, and remaining confounds. Covers measured method families. The appendices retain exact run-by-run inventories and conceptual ideas.
- [Literature with transferable recipes](literature.md) connects the papers to specific controls for our 2-D simulator.
- [Prioritized experimentation plan](plan.md) integrates [existing-method optimization](optimization.md) and new techniques. It separates intermediate measurement, continuation, validation and athlete promotion.

## What was checked

The [evidence snapshot](evidence.json) inventories the historical training ledger, verifies hashes of seven deployed reference checkpoints and both endpoints of 12 PR #32→#33 career comparisons, checks physics/start identities of the matched raw rows, and verifies the raw evaluation digests for all three long cohorts. It also recounts the finish-rate difference between selected candidates on validation and independent starts. The mean independent-minus-validation differences were −6.25 points for A (4 careers), −1.39 for B (6), and −4.17 for Leap (2). These small samples combine selection effects with panel variation. They cannot identify the size of either component. The [original Tier 1 evidence](../../rl-study/index.md) and [PR #33 provenance](../refinement-evidence/provenance.json) remain authoritative for their registered studies.

From the checkout root, run the following using the parent research workspace with the archived runs mounted. It reads stored files and runs no simulator.

```sh
python3 docs/plans/rl-reassessment/check_evidence.py .. | diff - docs/plans/rl-reassessment/evidence.json
```

[Overnight execution and independent results](../overnight-athlete-improvement.md)
