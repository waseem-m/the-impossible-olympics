# Why PPO? A four-method race

**Future work • development only • no new results yet**

Add a separate algorithm comparison to the [project design](IMPOSSIBLE_OLYMPICS_PLAN.md). Keep the main Atlas–Jolt study, its common PPO settings, its planned independent training pairs and its evaluation bank intact. This comparison asks a different question.

> When four learners practise exactly the same changing conditions, which learns to travel furthest on a fixed budget of simulator experience, and how consistently?

[ACML Lecture 10, slide 31](https://acml.teddylazebnik.com/rl-course/slides/ACML_RL_Lecture10_Policy_Gradients_and_Actor-Critics.pdf#page=31) compares the first three methods below on one problem. Slides 35–36 cover Gaussian actions. We extend that classroom exercise to six continuous motors and add PPO with GAE from the [Haifa summary, pp. 9–11](Impossible_Olympics_Fresh_Start/Course/Originals/course_summary.pdf#page=9).

## What changes between learners?

At decision t, let Gₜ be the total remaining reward, Vₜ the predicted remaining return and δₜ = rₜ + Vₜ₊₁ − Vₜ. Set γ = 1 and the terminal value to zero. Use the joint log density of all six sampled actions.

| Method | Actor learning signal | Value target | Question |
| --- | --- | --- | --- |
| REINFORCE | Reward-to-go Gₜ | No critic | Can complete race outcomes teach a useful stride? |
| REINFORCE with a learned baseline | Gₜ − Vₜ | Gₜ | Does subtracting expected performance reduce noisy updates or improve learning? |
| One-step actor–critic | δₜ | rₜ + Vₜ₊₁ | Does bootstrapping help, or do inaccurate early predictions hurt? |
| PPO with GAE | Aₜ = δₜ + 0.95 Aₜ₊₁, used in the clipped ratio objective | Vₜ + Aₜ from rollout estimates | Does the complete PPO recipe provide better distance, stability or sample efficiency? |

The first two methods compare the effect of adding a baseline. The next comparison changes credit assignment and critic targets. The PPO comparison changes several things at once, including how often data are reused. A PPO win alone cannot identify the effect of clipping. If that becomes a central claim, add a separate matched test varying only the clipped objective, with the same GAE, ratios, minibatches and optimization passes.

## Keep the comparison fair

- **One training schedule.** All four learn from scratch under Jolt's switching schedule. Keep the existing 12.8 s scientific race, 21 observations, six Gaussian commands, physical strengths (40% gravity, 25% friction, 35% rear drive), 256 decisions and displacement reward. Each learner sees the same per-lane reset states and physics schedules within a seed. Their movements are free to diverge. Never assign a different algorithm to each practice camp.
- **Same actor.** Use the same two 64-unit tanh layers, initialization, learned Gaussian scales and zero-initialized trainable physics columns. Match initial actor tensors directly within each seed. Use a separate value network where needed. Keep optimizer family, gradient norm cap and observation scaling common. No advantage normalization or entropy bonus. Evaluate bounded mean actions.
- **Faithful updates.** For the first three methods, compute the actor gradient from log probability times the detached signal. Take one full-batch actor step per six fresh episodes and one value step where applicable. Compute targets from the pre-update critic, with no gradient through targets. The one-step label refers to the TD target. This is a batched implementation. For PPO use the existing ten epochs and minibatches of 128. Log the number of optimizer steps and wall time. Matching simulator steps does not match compute. A full-batch update cadence may disadvantage some alternatives, so bound conclusions to these implementations.
- **Match tuning opportunities.** Screen four settings per method on two common development training seeds for 256 rounds each. Try Adam rates 0.0001, 0.0003, 0.001 and 0.003 for each of the first three methods, using the same rate for actor and critic where present. For PPO cross rates 0.0001 and 0.0003 with clip widths 0.1 and 0.2. Select within each method by the mean validation score across both seeds, breaking ties by lower seed spread and then lower rate and clip width. Report all trials. Checkpoint selection uses the prespecified last round for every method.
- **Separate selection and comparison.** Before training, reserve eight development starts for tuning and a disjoint set of ten development starts for comparison. Use the same scripts and starting conditions across methods. Lock the settings, then train five new matched seeds per method for 512 rounds each. Keep all these seeds and starts separate from the main study and its evaluation bank. The PPO choice here concerns one practice schedule. The main study retains its separate, joint Atlas–Jolt selection rule.

## Score and diagnose

For each training seed, average distances across starts for each script. Give half the score to the mean of the four fixed scripts and half to the mean of six changing scripts. For each abnormal world X, the changing scripts are Earth → X → Earth and X → Earth → X. Use the same switch times across learners and both directions. Show fixed and changing scores separately as well as the combined score.

**Primary outcome** is distance in metres at the final training budget. Show every seed, the mean, and paired differences against PPO. Five training seeds give five independent training comparisons per opponent. Repeated starts do not multiply that number. Report ties and reversals. Include learning curves at rounds 0, 64, 128, 256, 384 and 512, mean inversion time, motor saturation, numerical failures, optimizer steps and elapsed CPU training time. For a baseline variance claim, measure it directly using the same frozen policy and batches, or describe only the observed variability in performance.

Before full runs, check returns on a two-step example with rewards 1 and 2 and values 0.5 and 1. The returns should be 3 and 2, baseline-adjusted signals 2.5 and 1, TD errors 1.5 and 1, and GAE 2.45 and 1. Check zero terminal continuation, detached targets, raw log densities, actor and critic gradient separation, fresh rollouts and matching schedules. Confirm that a random or zero-action controller gives a meaningful scale for poor performance. Preserve crashes, stationary behavior, falls and regressions. Treat numerical failure as a reported failure, never a fabricated distance. Rank complete settings ahead of failed settings. If every setting fails for a method, investigate before making a comparative claim.

## Budget and presentation

At 1,536 environment steps per round, screening costs 12,582,912 transitions and the five-seed comparison costs 15,728,640, for **28,311,552 additional transitions** before evaluation. This is a planning ceiling for those runs. Reuse identical cached PPO trials only if the full protocol and seed separation agree. Benchmark the new implementations before committing compute. If resources are tight, reduce the algorithm comparison symmetrically to two prespecified settings per method and three comparison seeds, label it exploratory, and protect the main Atlas–Jolt pairs.

For the 15-minute presentation, allow about two minutes for one learning-curve figure and a short replay using the first prespecified comparison seed and start. Ask the audience which method will win. Reveal the repeated results after the clip. Show what the comparison taught us even if the original PPO choice loses. In that case report the trade-off and retain the original scientific protocol. A new study with a different learner would require a separate decision.

**Why keep DQN separate?** Standard [DQN](https://acml.teddylazebnik.com/rl-course/lecture-08/) requires discrete actions. Even five levels per motor give 15,625 joint choices. If a value-based demonstration is later desired, compare DQN with a categorical policy on the same discrete controls and label that as a separate task. A poor result using a restricted menu cannot isolate the effect of the learning rule.
