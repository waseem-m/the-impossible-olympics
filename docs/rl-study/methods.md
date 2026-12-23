[Report home](README.md) · [Methods](methods.md) · [Athletes](athletes.md) · [Study index](index.md) · [Roadmap](roadmap.md)

# 4 · How we taught the athletes

Keep the question about robustness separate from the tool used to study it. We can change when an athlete meets a physical law, choose difficult but legal layouts, or consult an older policy when a skill deteriorates. Each intervention needs its own control. For instance, longer practice by itself could help a student with a new coach. Its comparison runner should get the same number of extra decisions.

A biped takes 125 actions each second. A “good jump” includes the approach, force at takeoff, flight and the stable steps after landing. The action just before the finish line rarely deserves all the credit. Our methods change **how we assign credit, which experiences the learner gets, or who supplies the target action**. These are separate choices.

## Learning directly from reward

An actor predicts a mean for each motor and learns how much noise to add. Training samples an action, clips what goes to the simulator and records the unbounded draw for its probability. A critic estimates the remaining return. The advantage asks whether the outcome exceeded that estimate. Positive advantages encourage similar decisions. At an ordinary scored start we use the clipped mean. A sampled-action test changes the question.

| Method and class | Intuition and motivation | Implementation change and finding |
|---|---|---|
| REINFORCE / MC, policy gradient | Reward commands that precede a good outcome. | Weight log probabilities by Monte Carlo returns. Simple, with variation from the entire remaining race. Averaged 9.06 m. |
| REINFORCE with baseline | Judge the outcome relative to what this pose usually promises. | Subtract a learned state value, still using the realized future. 7.88 m in the main comparison. A baseline offers no guarantee of a better fitted policy. |
| One-step actor–critic / TD | Let the critic predict what happens beyond the next command. | Replace the long return by one reward and a bootstrapped value. A weak critic can mislead early training. 0.55 m in the main recipe. |
| PPO with generalized advantage estimation (GAE) | Combine short and long estimates, then reuse recent data without strongly rewarding very large changes. | Multiple shuffled passes through fresh rollouts, clipped probability ratio, fitted critic. 40.68 m. The strongest tested recipe at this sample budget. |
| Exploration, optimization and feature controls | Learn how much variation helps. | Change initial Gaussian spread, learning rate, epochs, advantage horizon, clip width, input scaling, or frequency of updates. [Evidence](experiments.md). |

PPO clipping limits the incentive for some changes. It never promises that the agent will stay close to a much older policy. If a standing lesson ends and the learner spends millions of decisions running, its new data can contain virtually no stationary examples. This is the motivation for Memory Coach.

## Changing practice and incentives

| Approach | What happens in practice | Classification and lesson |
|---|---|---|
| Blitz | Train on Earth. | Single-domain PPO. High distance can survive a change even with an unconventional gait. |
| Atlas | Use several worlds but hold each constant for the episode. | Episodic domain randomization. Learns several motor-to-motion relationships. |
| Jolt | Change the physical law while moving, balancing exposure across lanes. | Within-episode domain randomization. Practises transitions, with no reliable overall advantage. |
| Shaped gait and posture | Withhold credit for upside-down motion, change support bonuses, use whole-body control and select by supported alternation. | Reward and architecture experiments. Finishing a race alone admitted hopping. |
| Point → Centre → Surge | Pay for the tracked point, then whole-body travel, then penalize lateral drift. | Reward design. The arrow describes problem revisions. Individual fits can start fresh. |
| Specialist continuation | Carry a prior network into harder jumps, different speeds or a particular physics event. | Transfer and fine-tuning. Parent choice and cumulative cost matter. See [exact variants](ledger.md). |
| Height-aware specialists | Supply local terrain measurements. Test the frozen actor with truthful, fixed and misleading readings. | Observation design and causal input interventions. Height reliance differs by body. |
| Safe / Fast / Win | Reward verified prefix and legality, add time credit, or compare with a frozen field. | Terminal reward design. All start from the same modified Vault parent. Objective-dependent speed and reliability. |
| Direct | Practise the entire final race from random weights. | Single-task PPO. Strongest original final mean. |
| Progressive | Keep racing while moving from low to medium to full bars. | Difficulty curriculum. A modest advantage in one restart comparison. |
| Sequential Academy | Learn station, recovery, run, vertical jump, moving jump and low hurdles, then race. | Task curriculum and sequential transfer. High standing acquisition, weak race composition. |
| Mixed / Refreshers / Running first | Change order while keeping the original lesson totals. | Interleaved or reordered curricula. Every return to a lesson buys fresh experience. |
| No vertical | Replace vertical practice with more moving jumps. | Dose substitution. Reveals a trade-off, little final race benefit. |
| Late | Save one stand unit until very near graduation. | Targeted rehearsal using fresh decisions. Tests whether recency alone suffices. |
| Mean-only restart | Keep the motor mapping, renew critic, optimizer and spread. | Initialization transfer. Helps separate reusable behaviour from optimizer history. |
| Longer careers | Double all lessons or give the extra units to full racing. | Budget allocation. Four allocated seed blocks. |
| Student follows demonstrations | Fit an actor to recorded actions of a specialist. | Behaviour cloning. Addresses sparse contact with successful later states. |
| Student asks Spring | Let the learner visit its own states and ask what the specialist would do. | Interactive imitation related to DAgger. Reduces the mismatch between demonstration and deployment states. |
| Preview | Add obstacle information to the assisted student and compare at fixed label budget. | Sensor intervention. The richer actor can use extra inputs in the exam. The ordinary student demonstrates transfer without them. |

For Safe, a legal jump prefix of length $J$ earns $J/7$. A legal finish adds $1+\lambda(1-t/30)$ where $t$ is seconds. Safe uses zero and Fast uses four for $\lambda$. Win uses the fraction of four frozen rivals beaten or tied under the race rules. Their historical training is an extra resource for Win. Changing the payout can change both willingness to risk a collision and pace.

## 4.1 · When is the teacher the athlete itself?

Use three questions. **Whose experience is it? Which predictions are matched? How are the teaching examples chosen?** A student trained against an explicit target from its own policy history is using policy self-distillation. A return, a stored action, a copied parameter or a solved alternative can be useful without satisfying that definition.

| Student | Source and update rule | States and loss | Extra resources and deployment | Classification |
|---|---|---|---|---|
| Memory Coach | Own post-balance actor, frozen after the fourth unit in the ordinary schedule | Old balance observations, squared distance between raw action means alongside PPO | 8,192 saved states and extra model passes. Only student runs. | Previous-policy self-distillation for continual learning |
| Recent | Own policy before each rollout update, targets held through its PPO epochs | Same indexed rows and distance | Same replay arithmetic. Only student runs. | Short-horizon self-distillation and stability control |
| Best / School | Own historically selected policy or several task-specific snapshots, fixed | Historical state–action examples, supervised fits | Archive and labels. One fitted actor. | Retrospective self-imitation or offline policy distillation when matching the policy outputs |
| Winners / Highlights | Legal races or successful consecutive clips | Filter on observed success, regress actions | Selection uses historical scoring. No online judge. | Filtered self-imitation, distinct from a full advantage-weighted SIL algorithm |
| Own paths / questions | Own frozen task policies | Fit stored paths or label states actually visited by the student | Additional collection and teacher calls. Shared, last-layer or conditional outputs. | Multi-skill self-distillation when targets are own predictions |
| Assisted conditional student | Own earlier stand and recovery policies added to a racer trained with Spring | Preserve motion path and train a stationary output selected by existing command | Extra 390 weights for a second affine head. No teacher at inference. | Self-distillation nested inside external transfer |
| Spring Copy | Frozen Early predicts on current student's states | Forward Gaussian KL alone for actor | Teacher passes. Single deployed actor. | Self-distillation. Early copying itself checks zero change. |
| Spring Anchor | Same frozen teacher | PPO and half-weight ordinary forward KL | Same collection and passes | Reward-guided self-distillation |
| Spring PPD | Same frozen teacher | PPO and half-weight ratio-weighted KL | Same exam inputs and single actor | Adaptation of Proximal Policy Distillation to two ages |
| Spring finish readout | Later Spring supplies outputs on relevant states | Fit terminal layer of earlier network and optionally scale change | One trunk and additional head. Clock chooses phase. | Within-career output distillation, followed by extrapolation for Kick |
| Rival memory | Frozen Relay rival targets while student trains on Switch | Preserve earlier predictions on old observations | Cache and fitting. No opponent ID required. | Policy self-distillation for retention |
| Alternative decisions | Current rival snapshot improved using simulated timing outcomes, refreshed every eight updates | Reach-weighted cross-entropy to improved probabilities | Privileged outcome table during fitting only | Feedback-based policy improvement with self-distillation. Outcomes contain extra information. |
| Notebook | Same idea restricted to choices recorded during parent training | Ignore hidden alternatives, compare known calls with waiting | No new outcome labels. Old records still cost storage and fitting. | Offline feedback-based self-teaching |
| Physics Coach or Copy | Informed Switch labels the student's current body in the real law | Gaussian forward KL with or without PPO | Four hypothetical motor responses computed on every decision, including at deployment | Privileged motor self-distillation |
| Physics Label | The simulator names the current law during practice | PPO plus squared error on the three mixing coefficients | Same motor inputs during the race as the other learners | Supervised auxiliary task |
| Parameter tether | Use Early Spring's stored weights to bias Late's continuation | Quadratic weight penalty plus PPO | Historical weights, no action targets required | Parameter regularization |

**The plain-language distinction.** Rewind to a stronger model and use it directly, and you have checkpoint selection. Start training there, and you have fine-tuning. Ask that model for an answer and fit a different policy to the answer, and you have distillation. If it is an unrelated teacher such as Spring advising an Academy student, the transfer is external. Storing old inputs is replay. Matching prior outputs on those inputs adds distillation. Repeating the lesson live is rehearsal. Continual learning describes the goal of preserving ability across changes.

### Inside one Memory Coach update

1. At the end of balance, keep the last four stochastic rollouts, including mistakes. Freeze a copy of the post-update actor. The examples cover states the learner visited during training.
2. Collect 2,048 fresh decisions on the current lesson. Compute GAE and the usual PPO targets only from those trajectories.
3. For each 256-row minibatch, draw another 64 balance observations. Compare all six current means with detached teacher means. A weight of 30 scales the mean half-squared vector error. The critic and exploration spread have no direct memory target.
4. Update with the summed gradient. Across seven passes this makes 56 optimizer steps per rollout. Plain, Review and Late also evaluate the auxiliary path with zero weight. Recent changes only the reference for the matched memory comparison.
5. Remove the memory and teacher before scoring. The student must stand from a fresh reset, recover from a push or race using its own actions.

The actual loss is **mean matching**, despite earlier descriptions as KL. A mean penalty coincides with a scaled Gaussian KL only under restrictive shared fixed variance assumptions. A student can match means on saved poses and still behave differently after a new initial error. That is why the study scores whole episodes.

### Why Spring and the rival ask different questions

Spring can be asked for an action even on a state where the current runner is failing. The loss can train corrective behaviour, but the old teacher may have no good answer there. The rival can instead simulate **all** 21 possible call times under a fixed runner. A learned teacher can incorporate outcomes that its original preferences missed. The equal-information direct optimizer tests whether turning outcomes into a distribution helps beyond obtaining those outcomes.

### Learning to feel a change in physics

Imagine driving on ice after the dashboard goes dark. You can compare your last few steering commands with what the car actually did. Switch has a similar clue in its joint and body velocities. Before the first affected movement, two worlds can still be indistinguishable. No one can reliably infer a freshly randomized switch from identical inputs.

We keep Switch's motor network intact. At each decision it predicts one response for each possible law, always for the **same current body**. A small trainable network uses 128 milliseconds of recent motion and commands to combine those responses. It starts by relying on the Earth response. During practice the old Switch with its gauge on can identify the appropriate response. At test time the student must choose without that privilege. The four candidate responses remain available, so the price includes running the old network.

Compare four ways of learning those coefficients. Ordinary PPO receives reward. Coach adds the discrepancy between the student's motor distribution and its informed earlier self's distribution. Copy learns only that discrepancy. Label gives PPO the actual law as a training target. All classifiers or teachers lose access to the current law as an input to the racing policy. The weights can be negative, so they represent signed corrections. [Equations](reference.md#switch-without-the-gauge) · [Experiment](experiments.md#the-blind-medley).

### Four ways to continue a struggling specialist

Taking smaller PPO steps tests whether further updates erase a useful solution. Pulling parameters toward Early tests a weight-level alternative to imitating its output. Restoring Late's value network tests whether discarding the critic was costly. Restoring Adam too tests a broader historical recipe that includes a different objective. Pair the first three with the same controlled practice. Keep historical resumption separate. Rollback simply reuses Early and costs no new practice. [Design and fairness](common.md).

### How the literature connects

* Rusu and colleagues describe compressing policies by matching their outputs. Ross and colleagues explain why letting the learner visit states and collecting expert labels there can address drift from demonstrations. Our clinic combines these ideas with continuous motor targets.
* Oh and colleagues' SIL uses return information to privilege good past decisions. Our archive tests a simpler filter using legality. The distinction matters when the runner jumps one bar beautifully but arrives badly positioned for the next.
* Spigler's PPD motivates training with a reward signal and an explicit distribution target on student states. The ordinary KL and copy-only controls ask which pieces were necessary here.
* Hübotter and colleagues motivate using richer feedback during training. The rival's probability tilt is mathematically closer to relative-entropy policy improvement as in Abdolmaleki and colleagues. It uses a numerical counterfactual table. See [the derivation and references](https://github.com/waseem-m/the-impossible-olympics/blob/99ebd2b4b6393c9213b2bdd5d8b73d9782f87204/extras/choices/RESULTS.md).

These extensions connect policy distillation, continual learning, interactive imitation and feedback-conditioned teaching to concrete control problems. The rival learns from simulated alternatives and the runner learns from its own privileged policy. Neither implements a language-model SDPO training pipeline. See [research background](reading.md), [equations](reference.md) and [open directions](roadmap.md).

[Next · Experimental questions](experiments.md)

## 4.2 · Teaching by changing the test the athlete practises

In [running](running-test.md), a paired exchange sends one lane from Earth to a different law and the other in the opposite direction. The two lanes spend the same total time under the two laws as a pair that never switches. Repeating across all three pairs at every command controls the opportunities to learn each law. It deliberately changes the poses in which the athletes experience it.

A rival chooses a legal challenge. The timing rival repeatedly chooses between waiting and acting. Acting ends its choices. A [hurdle rival](hurdle-test.md) chooses one layout and then watches. The second setting is a contextual bandit. The context is a body measurement and the action is one of six orders. Its reward is one for a failed finish. The hurdle race is still a long control problem for the athlete.

The rival and athlete learn in separate stages. First freeze the athlete. Reward the rival for making this athlete struggle. Next freeze the rival. Give copies of the athlete equal extra practice, with and without the rival. Finally remove the rival and grade the athletes. This distinguishes finding weaknesses from teaching better responses. The adversary has a bounded menu. The study makes no equilibrium or worst-case optimality claim.

In the Cat recovery test the teacher sees the student's current observation. We penalize disagreement between the teacher's distribution and the student's on these states. A saved sequence of commands alone would give poor advice when the student has already drifted away from the recorded trajectory. Copy tests whether teacher supervision needs the student's actor reward term. Rollback tests whether the new policy is worth training at all.
