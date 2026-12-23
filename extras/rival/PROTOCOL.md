# Can a rival beat a clock?

**Development experiment, fixed 15 December 2026.** This independent event follows the [project scope](../../METHODOLOGY.md). Test one-sided timing against two frozen walkers. The attacker never controls the athlete or increases the severity of an event. The athlete never learns in this study.

## What changes?

Choose Relay, the leg specialist, as the primary runner. Switch, the generalist, tests transfer without retraining. They receive the normal public warning two seconds before a seven-second interval at 35% left drive. The restoration warning is also unchanged. Announce at 1.0, 1.4, …, 9.0 seconds of a 20-second race. Waiting at 8.6 commits to 9.0. The original Live scenario announces at 3.0, weakens the left leg at 5.0 and restores it at 12.0. A runner can fall at any time. Never discard a scheduled race.

The complete simulator state includes an unobserved reset, joint positions, velocities and contact dynamics. A rival sees only the decision time (one-hot), torso height, tilt and their velocities, forward speed and two indicators of foot load at least 10% of body weight. It sees the last unannounced state before the runner can respond to the new signal. No key, future observation or hypothetical score is a feature. At an unannounced fall the assignment defaults to the last deadline. Onset requires an actual subsequent motor command. Carry the final distance forward after a fall.

**Return.** Wait or announce. Give zero for continuing, then −x(20 s)/20 once. Use γ = 1 so that waiting itself earns nothing. The RL objective is expected negative distance. Report runner distance in metres, survival, exposure, and distance from restoration b to b+2 as x(b+2) − x(b), including any earlier stop. Delaying a change can leave a different amount of time for an athlete to fail. This is why a successful attack must beat controls using the same allowed times.

## Frozen counterfactuals

Generate all 21 assignments in independent MuJoCo runs per development reset. Keep the projection of the pre-warning state and outcome for each. Check prefix equality and the exact number of weak steps. A wait reveals only the next observation. An announcement returns only the selected terminal reward. The lookup is exact for these deterministic policies, reset keys and announcement grid. PPO samples fresh on-policy episodes over a finite empirical distribution. This is neither a learned world model nor a replay buffer of policy actions. Validate against new uninterrupted simulations.

| Block | Keys | Use |
|---|---|---|
| Pilot | 370000–370011 | Engineering and feasibility only |
| School | 371000–371767 | PPO practice on Relay only |
| Practice | 372000–372255 | Rate selection on Relay, strongest fixed time per runner |
| Challenge | 373000–373511 | Frozen matched evaluation on both runners |

For each of 12 rival seeds (7101–7112) train a discrete PPO policy with separate 32×32 tanh networks, two logits initially biased toward waiting (announce bias −2.75), initial rates 0.0003 and 0.001, 32 lanes × 64 steps × 80 updates, six epochs, batches of 256, clip 0.2, entropy 0.005, GAE parameter 1, value coefficient 0.5, gradient limit 0.5 and normalized advantages. No early stopping. Use the final checkpoint. Select the single rate minimizing Relay's mean practice distance across the 12 deterministic rivals, preferring the smaller on ties. A control trained at both rates gets exactly the same observations with all seven physical features zeroed. Select its common rate separately. No tuning on Switch for the learned actors. On a tied logit, wait.

## Evaluation and scope of inference

1. Compare the regular time, uniform random time (exact expectation), the strongest constant time on each runner's practice set (earliest on ties), first left-foot load ≥10% with the right below 10%, time-only PPO and the selected state-aware PPO.
2. For each learned rival, reassign its chosen times uniformly across challenge starts. Report the **exact expectation** over all permutations, including fixed points. This preserves the timing histogram. An advantage here tests whether matching actions to particular starts adds value. It does not establish that a particular sensor caused the gain.
3. Lower displacement is stronger. Primary benefits on Relay are fixed minus learned and reassigned minus learned. Require both positive with simultaneous confidence bounds to claim superiority. Use paired crossed bootstrap resampling of starts and rival seeds with replacement, recomputing reassignment inside each replicate. Report 97.5% two-sided intervals for the two primary contrasts and descriptive results for transfer. The selected rate, runners, development training keys and clock tuning are held fixed. Include the strongest fixed time **in hindsight** and the per-start minimum as diagnostic bounds with access to test outcomes. Never use them to choose a policy.
4. Preserve every result, including failed or unexposed starts. Report the control selection process, compute and attack distribution. No equilibrium, two-sided learning, physical robustness gains or generalization to another sport follow from this study.

This uses course policy gradient, a value baseline, exploration, discrete PPO, partial observations and finite-horizon control. The timing game, matched reassignment and exact simulation table are project design and statistical evaluation. [Pinto et al.](https://proceedings.mlr.press/v70/pinto17a.html) study adversarial training for robustness. We freeze the protagonist and ask a narrower question about when to announce a disturbance. No alternating optimization or external learning algorithm enters this study.
