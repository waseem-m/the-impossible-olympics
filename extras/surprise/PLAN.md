# Switch loses the instruments

22 December 2026 • Exploratory development pilot, registered after the [eight-start probe](PROBE.md), before fitting a student.

## What might actually be learned?

Switch already practised every physical law. Hide all announcements **and** the current law, including its products with body features. Could the walker learn a new feedback skill, using its own changing velocity and motor commands to pick a response? During practice only, ask the same frozen runner what motor distribution it would have used on this body with the current law visible. Information about future changes is absent even from the teacher.

This is a partially observed control problem. At the instant of a randomized change the athlete may have no physical evidence yet. The teacher has an advantage. A student improving on the sensor-deprived parent would show acquisition **of a sensor-free response**. Beating informed Switch is a separate question. It would take new laws or new motor tasks to establish broader acquisition. Good Earth performance can come from the protected motor basis. It cannot by itself establish an effect on forgetting.

## Controlled comparison

The existing [20-second biped](../METHODS.md) uses one command every 8 ms, with four 2 ms integration steps, the original speed, posture and fall reward and the unmodified command-boundary fall rule. Use the original 25% gravity, 5% friction and 35% left-leg drive. At every decision project 26 body and clock features onto **all four** possible readings with no warnings. The frozen Switch network gives four raw means m0…m3. Use the same learned standard deviations for all. No student observes which case is real. The motor policy is one diagonal Gaussian with mean

    m = m0 + Σᵢ wᵢ (mᵢ − m0),   i = Moon, Ice, Leg.

The small trainable network outputs three signed coefficients bounded by 1.25. Start exactly at zero, yielding the Dark controller. This allows both mixtures and corrections outside the convex hull. It preserves the original runner's repertoire by design. Use the last 16 observed transitions (128 ms), including requested actions and velocity changes. No delivered torques, event labels, contact IDs or hidden-state differences enter the actor or value estimate. During evaluation construct all candidate means in the same order using the same solo CPU operations, then clip final commands.

| Arm | Actor gradients |
|---|---|
| PPO | Ordinary clipped Gaussian PPO on the new actor |
| Coach | Same PPO plus 0.02 × mean forward KL from the informed original at the student's states |
| Copy | Same KL term alone, on the student's own states |
| Label | PPO plus unit squared error summed over three coefficients to the actual one-hot law, zeros on Earth |

Equalize batches, model, initialization, exploration noise by decision, streams, simulated decisions, optimizer opportunities, critic, computing both auxiliary terms and scenario generator. Only the indicated gradients differ. The critic uses separate weights. Do not backpropagate a label, teacher or value signal into the PPO-only actor. The Copy arm fits its unused critic for matching. KL uses pre-clip Gaussians and equal frozen spread. Label tests whether direct sensor supervision explains a gain. It has different loss units. No claim of equally tuned methods.

### Pilot lock

* Two paired continuation seeds 9511 and 9512. Eight lanes × 256 decisions × 32 rounds = 65,536 per fit. Six epochs with shuffled minibatches of 256, advantage normalization, clip 0.16, discount 0.9965, GAE 0.984, separate Adam optimizers with step size 0.001 and gradient norm limit 0.5. Use 0.01 times the native reward for the value target. Monitor clipping, motor saturation, exposure and updates. No checkpoint search.
* Each lane practises single changes only, cycling the three worlds in shuffled blocks with the same key stream within each training seed. First change at 1–4 s inclusive, then 3–7 s of changed physics, then restoration. Early falls reset immediately and change realized exposure. Count those changes. No exact time-balancing claim. No direct medley training of the new actor.
* Probe keys are excluded. Use 9502000–9502007 for a development test of the mandatory last policy with all five events in [the probe](PROBE.md), unannounced throughout. Include Present and Dark on those same trials. No multiple-use benchmark or access to protected banks. Report every arm and seed, including reversals.
* Main metric is the equal-weight mean of metres by the end of four changed events, carrying position after a fall. Report paired differences against PPO, Dark and Present, survival, displacement and survival in the two seconds following onset and restoration, Earth cost and separate medley scores. A single case of survival is not a robust strategy. Distance and survival can disagree. Earliest and last effects remain unconditional, including early failures.
* Continue a self-teaching arm to a fresh-seed replication if it improves on Dark by ≥4 m and on PPO by ≥2 m on the changed average, with positive PPO contrasts in both seeds, and Earth costs ≤5 m vs Dark. If both qualify take both. Always include PPO, Label, the two frozen references and the original nominated Coach in replication. A label-only gain is not a self-distillation result. In the absence of a pass use training diagnostics to make at most one new, separately registered engineering pilot if warranted. No broad tuning. Replication needs its own lock, new seeds and starts, mixed sequences involving leg weakness as a new test and a guard for pre-existing projects. Never pool pilot and replication to claim significance.
* One selected ancestry shared by all. The [historical ledger](../results/ledger/cost.csv) and [public roster](../live/specialists/roster.json) give Walker (3,080,192 decisions), physics2/balance/1920, physics4/moon/768, physics5/mix/896, physics6/steady/768, physics7/all/1024, physics8/branch/1920 and balance/steady/**896**. Add 2,048 per inherited round. Total 19,857,408 before our pilot. Charge simulation, optimization, label access, teacher inspection and computation explicitly. Paired continuation seeds measure variability conditional on this career.

### Method boundary

The course basis is partial observation, policy gradients, Gaussian control and PPO. See [the course guide](../../METHODOLOGY.md) and the [existing audit](../METHODS.md). The adaptation network, self-distillation and auxiliary signals are research extensions. [Rapid Motor Adaptation](https://arxiv.org/abs/2107.04034) motivates a history-based adaptation module. [Policy Distillation](https://arxiv.org/abs/1511.06295) motivates copying an action distribution. Querying a teacher on student states is related to [interactive imitation](https://proceedings.mlr.press/v15/ross11a.html). We use one runner, privileged at training time. We do not aggregate a growing dataset or train a new independent expert. The four-response construction and test of the learner's own private sensor are our design.
