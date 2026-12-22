# Can the same opponent beat its earlier self?

**Development extension, 22 December 2026.** The [first screen](PILOT.md) used untrained actors. The soft teacher at 8 metres averaged 37.32 m on 96 practice starts, direct optimization 37.57 and copying the best timing 38.71. The soft teacher's stochastic expectation was 41.30 m. The gap merits reporting both policies. That screen says nothing about beating a trained PPO player.

## New pilot

Use the timing study's selected PPO parents (rate 0.001) from the first **four** paired seeds 7101–7104. Never read the older challenge. Use all 768 school starts, all 256 practice starts, and Relay only. No different observations or larger networks. Compare these independent updates to the *same* parent.

1. **Advice** uses the 8 m privileged teacher and all reachable states in [the pilot](PILOT.md). Test a gentler 24 m tilt too. Refresh the teacher every eight full passes.
2. **Exact** directly minimizes the current stochastic policy's expected distance on precisely that table, divided by 20. Gradients include the probability of reaching each decision.
3. **Winner** copies the first minimum-cost announcement for each reset. Learn only along that hypothetical prefix. Forced final decisions and choices after falling have no loss.
4. **Reached** gives advice at 8 m and weights the log loss by the frozen student's probability of reaching the decision. This avoids an implicit emphasis on late states. It could diminish exploration of better late choices.
5. **Greedy** at 8 m evaluates waiting by the student's deterministic continuation instead of its stochastic one. It still moves the policy's log odds relative to the student's own stochastic prior.
6. **Clock** omits all body readings in both parent and student. Include the soft 8 m and exact alternatives with identical costs.

Use fresh Adam moments, epsilon 0.00001, maximum gradient norm 0.5 per policy, constant rates 0.001 and 0.003, 256 full passes. Save 16, 64, 128 and 256. Report every cell. The goal is to decide whether a powered comparison is worth doing, what feedback deserves a new test and whether deterministic and stochastic deployment give different answers. Estimate additional compute and count access to all simulated labels. This is a screen using previously observed starts. Freeze methods and data splits separately before any final test. All feedback here is privileged during training and absent from the deployed actor.

## Independent controls

Plan paired continuations of single-outcome PPO with the parent actor and critic and a fresh optimizer. A full pass uses 768 × 20 inputs per actor before masking. At 64 and 256, the corresponding counts match 80 and 320 further PPO rollouts of 2,048 decisions revisited for six epochs. Equal input presentations still leave different amounts of information, value fitting, gradient steps, visits and wall time. Keep all these costs separate. A clock or policy that fails to announce before a fall keeps the actual terminal distance. No victor is inferred from a practice score.
