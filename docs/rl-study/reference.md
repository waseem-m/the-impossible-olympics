[Report home](README.md) · [Methods](methods.md) · [Athletes](athletes.md) · [Study index](index.md) · [Roadmap](roadmap.md)

# B3 · Technical reference

## From observation to update

The simulator state $s_t$ includes physical quantities the athlete may never see. Its observation $o_t$ is a function of that state. A memoryless actor $\pi_\theta(a_t|o_t)$ samples a command. The simulator advances, pays $r_t$ and supplies another observation. The task is partially observed whenever two underlying situations can look the same. An episode ends on a task terminal condition or its horizon. A temporary collection cut allows estimating the remaining value.

For continuous control the policy usually has diagonal Gaussian noise. A mean network gives one output per motor. A trainable vector of log standard deviations controls exploration. The probability of the joint draw multiplies the component densities. The log probability therefore sums their logarithms. Bounding the physical commands after sampling can map many draws to the same executed action. Saturation measures how often that matters.

$$
G_t=\sum_{k\geq0}\gamma^k r_{t+k},\quad
\delta_t=r_t+\gamma(1-d_t)V(o_{t+1})-V(o_t),\quad
\hat A_t=\delta_t+\gamma\lambda(1-d_t)\hat A_{t+1}.
$$

$G_t$ is the remaining discounted payout. A true terminal sets $d_t=1$. The TD error $\delta_t$ is surprise relative to the critic. GAE combines surprises over time. Handle resets and truncated rollouts separately so an advantage cannot leak across an episode boundary. MC weights a policy gradient by $G_t$, a learned baseline replaces it with $G_t-V(o_t)$, and a one-step actor–critic uses $\delta_t$.

The PPO ratio compares the new probability of a recorded command with the probability during data collection. For $\rho_t=\pi_\theta(a_t|o_t)/\pi_{\rm old}(a_t|o_t)$ minimize

$$
L_{\rm actor}=-\mathbb{E}\left[\min\left(\rho_t\hat A_t,\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t\right)\right].
$$

A positive advantage encourages making the action more likely until the improvement is clipped. A negative advantage encourages the reverse. Clip width is neither a hard bound on all ratios nor a memory guarantee. Add value error to train the critic and optionally subtract entropy to encourage exploration. The ordinary PPO denominator is a sampling reference. Using it alone does not constitute a teaching loss.

## Extra objectives

**Academy memory.** For saved observation $x$, raw motor means $\mu$ and detached teacher $T$, add

$$
L_{\rm memory}=\beta\,\mathbb{E}_{x\sim B}\left[\tfrac12\sum_{j=1}^{6}(\mu_{\theta,j}(x)-\mu_{T,j}(x))^2\right].
$$

$B$ stores training inputs, including unsuccessful states. Coach uses $\beta=30$. Neither the advantage nor the return is replayed. With a fixed teacher the reference remains unchanged even after the learner drifts. Recent resets the reference every rollout update, so many small changes can accumulate.

**Spring.** Forward KL is a directed discrepancy between distributions. For the old teacher and student diagonal laws the contribution of one motor is

$$
K_j=\log(\sigma_S/\sigma_T)+
\frac{\sigma_T^2+(\mu_T-\mu_S)^2}{2\sigma_S^2}-\frac12 .
$$

Sum over motors to get $K$. The [implemented loss](https://github.com/waseem-m/the-impossible-olympics/blob/e457c87c577d5c03bb50250a811eb1dededa167c/extras/teacher/proximal.py) uses student observations. Copy uses mean $K$ as the actor loss. Anchor adds $0.5\,\mathbb{E}[K]$ to PPO. PPD adds $0.5\,\mathbb{E}[\max(\rho,0.84)K]$. The ratio in the latter term participates in differentiation. Teacher outputs are detached. The ordinary PPO clip is a separate operation. The comparison matches data volume and extra calculations across conditions. The teacher is Early even when the student starts Late.

**The rival.** If a runner would cover $D$ metres when challenged now and $W$ in expectation under waiting, the teacher modifies the current call probability $p$.

$$
q=\operatorname{sigmoid}(\operatorname{logit}p+(W-D)/8).
$$

If waiting gives the runner 8 m more, the odds of calling now multiply by $e$. Work backwards through the available times, forcing the last decision. Fit the student probability $u$ with $-q\log u-(1-q)\log(1-u)$ weighted by the chance a snapshot would still be waiting there. The targets and reach weights are fixed for eight updates. Direct optimization instead differentiates expected distance. In the second-opponent study a retention penalty preserves the distribution over first announcements. The feedback and retention terms solve different problems.

## Configuration card

| Setting | Original cat | Academy and Coach | Spring rematch | Timing rival |
|---|---|---|---|---|
| Actor and critic | Separate 2 × 64 tanh, 21 inputs | Separate 2 × 64 tanh, 64 inputs | Restore specialist actor law, new critic and optimizer | Separate 2 × 32 tanh, 27 inputs |
| Action | 6 Gaussian, initial log spread −0.5 | 6 Gaussian, initial spread 0.5 | 6 Gaussian, inherited | 2 logits, initial announce bias −2.75 |
| Collection | 6 × 256 | 16 × 128 | 8 × 256 | 32 × 64 |
| Epochs / minibatch | 10 / 128 | 7 / 256 | 6 / 512 | 6 / 256 |
| Discount / GAE | 1 / 0.95 in algorithm race | 0.993 / 0.965 | 0.998 / 0.995 | 1 / 1 |
| PPO ratio clip | 0.2 in core recipe, 0.1 in separate comparison | 0.2 | 0.16 | 0.2 |
| Adam learning rate | Core check 0.0003. Separate grids by study. | 0.00022 to halfway then linear to 0.00004 | 0.00002 | Select between 0.0003 and 0.001 by practice |
| Advantage normalization / entropy coefficient | Off / 0 | Off / 0 | On / 0 | On / 0.005 |
| Decisions | 1,572,864 main, 786,432 comparison | 12,582,912 ordinary | 32,768 additional | 163,840 policy slots |

The [specialist defaults](../../extras/practice.py) are 16 streams, 2,048 decisions per rollout, eight epochs, minibatches of 256, two hidden layers of 64 per head, discount 0.99, GAE 0.95, clip 0.2, no advantage normalization and no entropy bonus. Study-specific JSON overrides are linked per trial in B2. For example, a two-period hold consumes two 8 ms control periods per draw, so counters for policy decisions and physics periods must be distinguished.

These PPO configurations use value weight and gradient norm cap 0.5. One ordinary Academy student has 384 slots, 6,144 rollouts and 344,064 optimizer steps. Every 2,048 decisions per stream the Academy can cut a continuing episode with a value bootstrap. There are 192 rollouts in the initial four-unit balance lesson. Historical specialists vary by run. For exact settings use [core checks](../../finals/core/train.py), [algorithm selection](../../finals/design/COMPARISON_CHOICE.md), [Academy protocol](../../extras/academy/PROTOCOL.md), [Memory training](https://github.com/waseem-m/the-impossible-olympics/blob/c2eb8025cce0fa7b0f276519dfaa183010637913/extras/memory/train.py), [rival](https://github.com/waseem-m/the-impossible-olympics/blob/4d40da1552f8ee99976be9ea8ee2032a421149f2/extras/rival/PROTOCOL.md) and the [specialist ledger](ledger.md).

### Switch without the gauge

Feed the frozen runner the same body four times under four possible sensor readings, without a warning. This gives six-dimensional raw means $m_0,m_1,m_2,m_3$ for Earth, Moon, ice and weak drive. A trainable policy outputs $w_i=1.25\tanh(z_i)$ with zero-initialized last layer. Before clipping commands, combine them as

$$
\mu=m_0+\sum_{i=1}^{3} w_i(m_i-m_0),\qquad
\pi=\mathcal N(\mu,\operatorname{diag}(\sigma^2)).
$$

The common spread $\sigma$ stays frozen. Zero coefficients recover Dark. A coefficient of one with both others zero recovers the corresponding hypothetical response. For the true law $k$, the informed teacher's mean is $m_k$. The forward KL reduces to $\frac12\sum_j[(m_{k,j}-\mu_j)/\sigma_j]^2$ for each decision. All target calculations use the student's actual state.

PPO minimizes its ordinary clipped actor loss. Coach adds 0.02 times the average KL, Copy uses only the scaled KL, and Label adds $\sum_i(w_i-\mathbf{1}[k=i])^2$ to PPO. The Label target is all zero on Earth. At test time the student's inputs exclude $k$, motor delivery and future announcements. Its four candidate means are computed in a fixed order.

Each transition has 26 body and clock entries, six requested commands and 11 scaled and clipped differences. A shared 43 → 48 → 32 tanh encoder processes each of 16 transitions. Join its latest output and its means over four and 16 steps to the current 26 entries. A hidden layer of 48 predicts three coefficients. A separate network predicts value. One step is 8 ms, so the window covers 128 ms. Clear it at reset.

Eight streams × 256 decisions, six epochs, batches of 256, discount 0.9965, GAE 0.984, PPO clip 0.16, standardized advantages, Adam 0.001, gradient cap 0.5. Scale native reward by 0.01. Both pilot schedules used 32 rounds per 65,536 decisions. The balanced schedule continued to 64 rounds. [Actor and critic](https://github.com/waseem-m/the-impossible-olympics/blob/a108fe4ae27ebea5d4d42d7ccc7f1f69d414ce1b/extras/surprise/learner.py) · [Technology and course boundary](https://github.com/waseem-m/the-impossible-olympics/blob/a108fe4ae27ebea5d4d42d7ccc7f1f69d414ce1b/extras/surprise/PLAN.md#method-boundary).

## Interpretation and glossary

| Term | Meaning here |
|---|---|
| RL, policy, actor, critic | Reinforcement learning improves behaviour from feedback. A policy maps observations to actions. The actor parameterizes it. The critic predicts return. |
| MDP / POMDP | Markov decision process or its partially observed version. A hidden push or future obstacle can matter. |
| PPO / GAE / TD / MC | Proximal Policy Optimization, Generalized Advantage Estimation, temporal difference, Monte Carlo. MC in the original benchmark means REINFORCE. |
| Adam, MSE, tanh | Adaptive gradient optimizer, mean squared error and bounded hidden activation. |
| KL, PPD | Kullback–Leibler divergence and Proximal Policy Distillation. A target distribution provides more than a reward sign. |
| BC / DAgger | Behaviour cloning and dataset aggregation. Interactive imitation labels states a learner visits. Project variants are described by what they actually collect. |
| SIL / SDPO / EMA | Self-Imitation Learning, Self-Distillation Policy Optimization and exponential moving average. Filtered clips, simulator feedback and a smoothed teacher are distinct ideas. |
| Replay / rehearsal | Reuse stored examples versus revisiting the task. A fresh PPO rollout may still use an auxiliary replay loss. |
| Seed / key / arm / career | Randomness of training, reset specification, experimental condition and one training history. The protocol defines which randomness is shared. |
| Slot / unit / round | Academy 32,768 and 98,304 decisions. A round is local to a trainer. |
| Parent / checkpoint / rollback | Source of inherited weights, saved stage and redeployment of a prior stage. |
| Legal prefix / DQ | Number of consecutive valid jumps from the start. A disqualification includes a missed rule even if the runner travels far. |
| Domain shift / negative transfer | Conditions change between training and testing. Negative transfer requires a specified baseline that did better without the prior training. |
| AUC | Area under a score-versus-budget curve, integrated by trapezoids and divided by span for an average. Compare only like grids and budgets. |
| pp / SD / interval | Absolute percentage points, sample standard deviation and uncertainty interval. A difference of 0.06 in probability is six points. |
| Paired test | Subtract scores within each shared block before averaging. A crossed bootstrap resamples both reset keys and training histories, retaining shared comparisons. |
| Family correction | Bonferroni allocates the error budget across contrasts. Holm adjusts ordered p-values. Inconclusive differences do not establish equivalence. |
| Oracle / hindsight | A bound that may inspect future outcomes. It is unavailable during a live decision. |
| Deterministic / sampled | Execute a mean or most likely choice versus draw from the learned distribution. The rival shows why it matters. |

[Method classification and examples](methods.md) · [Name lookup](athletes.md) · [Literature](reading.md)

## Field guide to the 20-second comparisons

The control cycle uses 50 ms for Cat and 8 ms for Biped. Both feedforward runners see 17 body features, three current-law readings relative to Earth and a fraction of time left. The last four channels have different order and scale by body. There is no future warning. A current reading cannot reveal the schedule. We initialize the gauge connections at zero and keep them trainable. On Earth they remain neutral, avoiding a random response to a gauge that was always zero. Clipping the delivered motor command leaves the original Gaussian sample available for PPO's likelihood calculation.

| Setting | Cat | Biped |
|---|---|---|
| Six-lane samples per update | 2,400 | 3,000 |
| Updates and minibatch | 2,048 and 120 | 3,000 and 150 |
| Discount and trace decay | 1 and 0.95 | 0.99 and 0.95 |
| Initial Adam rate | 0.0003 | 0.0001 |
| Plateau then linear taper | 512 updates, end at 0.00003 | 1,000 updates, end at 0.00001 |
| Failure rule | Keep tumbling | Check torso at every command. Stop progress after a fall. |

Separate 64 by 64 tanh policy and value networks, ten passes per sample, initial log standard deviation −0.5, clipping width 0.2, critic coefficient 0.5 and gradient cap 0.5. No explicit entropy bonus or advantage normalization in these running fits. The product of the discount and trace decay determines how rapidly a later residual loses weight. With Cat discount 1, credit still decays through the trace parameter.

Hurdle continuation uses eight lanes, 256 samples per lane, six passes, minibatches of 512, learning rate 0.00002, discount 1 and trace decay 0.995. Rate and rollout length differ from the original specialists. Use the [runner](../../extras/tier1/PROTOCOL.md) and [jumper](../../extras/tier1/HURDLES.md) protocols for separate policy, examiner and selector settings. The Cat hurdle and running environments also have different terminal rules.

When a law returns to Earth at time b, progress in the next two seconds equals position at b + 2 seconds minus position at b. We hold the last position after a fall. This quantity depends on entry speed, posture and motor actions. Interpreting it as an isolated feedback skill would require additional controls. Never substitute the cumulative distance at b + 2 seconds.
