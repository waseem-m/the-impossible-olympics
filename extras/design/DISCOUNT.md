# What does a swimmer get paid for?

The two existing groups with a shared nine-input observation and different rewards have diverged on the 24 ordinary development starts. For example, the first root-reward learner moved its body about 0.72 m. Its paired whole-body learner travelled about 7.05 m. The latter also moved its root about 7.06 m. A visually striking rotation is insufficient evidence that the slower policy optimized its own task well. Ask two questions about this gap before the final measurements. Keep the existing swimmer selection and race score.

## Change just the discount in training

Use the five paired seeds already used for the two basic rewards. Continue to use the exact same initial random parameters, 640 batches each with 2,048 decisions, rollout length 128 per lane, 20 s horizon, λ = 0.95, simulator, reward, observation and optimizer. Add one new training run per seed and reward, setting γ to 1 instead of 0.99 for finite-horizon PPO. Use the final checkpoint in every case. There is no search or swimmer re-selection from these arms.

Check that changing only γ preserves every sampled value in the first on-policy batch before computing returns and advantages. These last two arrays are expected to differ. Use the same checks on original vs new actors and actual SB3 settings. For the 100 comparison starts report forward whole-body distance, displacement of the root reference and lateral RMS per run. Compare within each seed, then summarize five paired differences. Changing γ changes the objective and the learning signals. Leaving λ fixed still gives a different trace decay γλ. Neither run is an optimal control solver.

## Change the measurement on a frozen trajectory

At decision k = 0,…,499 use the actual sampled displacement of a point, Δx(k), in metres, and Δt = 0.04 s. Sum γ^k times [Δx(k) − Δt × 0.0001 × ||u(k)||²]. This is the velocity reward multiplied by Δt. Repeat for both points and both discount factors with the exact same recorded motion. The root is the origin of the torso frame, **not a link end**. In the straight configuration the root is at the swimmer’s middle. The whole-body centre is the mass-weighted mean of all three link centres. The root can move relative to that centre when the joints bend.

Let d(k) be root progress minus body progress, both measured from their own initial positions. Then d(0) = 0. For a common command tape the difference between these two scaled returns is exactly

**(1 − γ) Σ[k=1 to 499] γ^(k−1) d(k) + γ^499 d(500)**.

Check the identity on every tape. The two terms separate offsets during the race from the offset at the end. At γ = 1 only the end term remains. This comparison does not re-integrate the motion under a new reward or say how a different policy would respond.

Use the 20 paired policies from these two factors, both γ values and all five seeds. Keep all starting states. For each discount and reward interpretation, compare the deterministic returns earned by both trained policies on the same starts. A slower learner can underperform even on its own objective. Avoid calling its behaviour optimal or calling a change of score alone a cause of performance. The extension’s other swimmer control comparing lane costs remains unchanged.

The classroom experiment uses the familiar filmed development start 81001 in isolation. There is no new RL algorithm. Discounted returns, reward design, continuous control and first-order actor–critic optimization are the same course concepts as before.
