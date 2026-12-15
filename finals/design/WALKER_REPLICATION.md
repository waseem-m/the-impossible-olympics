# Can we reproduce the selected gait from new training seeds?

The selected 20-second walker reached 95 finishes on the original 100 tests and 493 on the subsequent 500. The four earlier independent training repeats varied sharply, but used constant learning followed by a late taper. They did **not** follow the selected policy's actual two-stage optimizer schedule. Neither kind of check estimates how reliably a new training run will produce that gait at the same budget.

## Frozen follow-up

Before training these models, fix eight new training seeds 63801 to 63808. For each, train the selected scaled whole-body Gaussian PPO for 1,024 rounds at 0.0001. Continue from exactly the same actor, log standard deviations and critic in both arms, each with a fresh Adam optimizer, new episodes and the same new random seed within the pair (original seed + 100). The selected recipe uses rate 0.00003 for 480 more rounds. The comparison uses 0.0001 for 480 more rounds. Verify identical inputs to the update at the fork by checking parameters, settings, training seed and first rollout logs before any update can affect the environment. The only designed difference within each continuation pair is the learning rate. Keep every seed. Use the original 20 s training environment and every other setting from the selected gait.

Score the 1,024-round parent and both fixed endpoints on 100 new common starts 95601 through 95700. The checkpoint logs on the usual five screen keys are diagnostic only. No selection by checkpoint or seed. No extra training based on these results. No change to the existing choice, test, Live roster or presentation footage.

## Interpretation

Count the number of independent runs reaching at least 95 finishes out of 100 and the number reaching at least 95 full goals, separately. Show all eight per-seed values. For the primary paired comparison compute each seed's difference in the full goal count, lower rate minus constant rate. Summarize its mean, median, range and signs. Use a practical benchmark of a 10-point mean gain and positive differences in at least six pairs for recommending the reduction on its own. Compare each continuation with its parent descriptively. Keep the comparison of a specific selected policy with its new starts separate from this comparison of training recipes. A seed is the unit of replication. Even a well-estimated average over resets cannot replace multiple training seeds.
