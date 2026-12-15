# Which ingredients matter at this budget?

The comparison tunes four complete recipes. A gap between them could reflect data reuse, credit assignment, the trust placed in a sampled action or other choices. As a secondary check, keep the selected Jolt comparison PPO recipe and vary one setting at a time. Specify these arms while the four-method validation is being computed. Training and tuning outcomes from the original study cannot change.

Use the five seeds and ten development starts from the algorithm comparison. Preserve the original sample budget of 512 rounds of 1,536 decisions and the same test at the last round. Use the saved 0.0003, ε=0.1, λ=0.95, ten-pass PPO comparison as the common reference. Reuse exactly the same initial network, schedules, reset states and sampling streams. Do not tune any of the following comparisons or use them for policy selection.

1. **One pass.** Keep minibatches of 128 and use one epoch. This gives 12 optimization steps instead of 120. It changes both reuse and optimizer work.
2. **One-step advantage.** Use λ=0 in GAE. The actor uses only the current TD error and the critic gets the corresponding one-step target.
3. **Full-return advantage.** Use λ=1. As the rollout is a whole race, the actor gets reward-to-go minus the frozen baseline and the critic gets return-to-go, up to floating-point error. PPO's density ratio and repeated updates remain.
4. **Wider clipping.** Use ε=0.2, the value selected independently by the main two-camp grid. This tests sensitivity to the amount of clipping. Neither arm removes clipping or tests a different objective.

Measure the combined distance score, component means, paired differences, per-seed reversals, last-32-round ratio exceedance rates and optimizer costs. Validate shared first-rollout samples from stored data. Verify the λ endpoints by independent calculation. These are five paired observations for each contrast with shared controls. The other parameters are fixed even when a different setting might help. No comparison is a universal ranking or a test of whether one isolated idea explains the advantage over all other algorithms.
