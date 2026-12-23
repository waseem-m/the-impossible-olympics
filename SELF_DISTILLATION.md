# Self-distillation in The Impossible Olympics

**Research notes · 15 December 2026 · [Updated priorities](ROADMAP.md)**

**22 December update.** Memory Coach and Learning from Alternative Decisions are now active milestones, with the existing timing rival study between them. The original proposals and feasibility judgments below explain the choices. The individual protocols govern the experiments. The original Academy and Arena stay intact.

**Expanded study.** See [the embodied RL review](https://github.com/waseem-m/the-impossible-olympics/blob/7ed5ee0fa57ff4ef0e5171b02c134ef35ddae7ae/extras/teacher/LITERATURE.md), [bibliography](https://github.com/waseem-m/the-impossible-olympics/blob/7ed5ee0fa57ff4ef0e5171b02c134ef35ddae7ae/extras/teacher/references.csv) and [prioritized experiments](https://github.com/waseem-m/the-impossible-olympics/blob/7ed5ee0fa57ff4ef0e5171b02c134ef35ddae7ae/extras/teacher/ROADMAP.md). The retention test is [here](extras/memory/PROTOCOL.md). The [timing feedback protocol](https://github.com/waseem-m/the-impossible-olympics/blob/52ce66362c3c951fe74d9b9aac0b938ce90c55ce/extras/choices/PROTOCOL.md) spells out which choices the teacher can see, which choices the student can see and how to distinguish privilege from a benefit of self-teaching. The proposals below predate those protocols.

**Where in The Impossible Olympics do we already possess valuable information that our agents are currently throwing away?**

That is where I would look for genuine self-distillation opportunities.

## 1. What makes an integration genuinely SDPO-like?

The central idea of [Reinforcement Learning via Self-Distillation](https://arxiv.org/abs/2601.20802) is that an agent can produce better predictions when given rich environmental feedback, then transfer those predictions into its ordinary policy.

For our project, I would distinguish three categories.

- **SDPO-inspired.** The agent learns from a better-informed version of itself using feedback from its own experience.
- **Self-distillation.** Knowledge is transferred between different versions or configurations of the same agent.
- **Policy distillation.** Knowledge is transferred from another policy, potentially a specialist or privileged teacher.

All three are scientifically interesting. We should identify them accurately.

## 2. New integration opportunities

### Idea 1 — The Second Attempt

**Can an athlete learn from an opportunity to repeat a race?**

This is probably the most direct conceptual translation of SDPO into our setting. Imagine that an athlete encounters a previously unseen hurdle course.

**First attempt.** The athlete encounters seven hurdles and fails at the fourth.

**Second attempt.** The same athlete receives information about its previous performance, including its movements, obstacle encounters, mistakes and outcomes. It attempts the course again.

**Distillation.** If the feedback-conditioned athlete develops a better strategy, we transfer that behavior into the ordinary athlete, which must subsequently compete without seeing previous attempts.

```mermaid
flowchart TD
    A[Ordinary athlete] --> B[First attempt]
    B --> C[Collect performance feedback]
    C --> D[Feedback-conditioned athlete]
    D --> E[Second attempt]
    E --> F{Improvement?}
    F -->|Yes| G[Distill improved behavior]
    F -->|No| H[Investigate unsuccessful correction]
    G --> A
```

The important distinction from the counterfactual retry proposal is that we repeat the **whole event**, allowing the athlete to change its strategy substantially earlier. Perhaps the fourth hurdle was missed because the athlete landed incorrectly after the second.

Natural applications include hurdle courses, the physics Medley, swimming under different currents and adversarial disturbance schedules.

> Can experience from a second attempt improve first-attempt performance on unfamiliar environments?

The major risk is memorizing particular courses. We would need genuinely unseen course configurations for evaluation. Measure the teacher’s second-attempt gain separately from the student’s first-attempt gain.

**Assessment.** High research potential, substantial implementation difficulty.

### Idea 2 — Learning from the opponent’s alternative decisions

**This may be our cleanest experimental opportunity.**

Our [timing adversary](https://github.com/waseem-m/the-impossible-olympics/blob/timing-rival/extras/rival/PROTOCOL.md) chooses between waiting and announcing the disturbance. There are 21 possible announcement times. More importantly, the experiment simulates **every possible announcement time for each training start**.

After collecting those simulations, we possess information about what would have happened had the adversary chosen differently.

| Announcement time | Runner’s final distance |
|---|---:|
| 1.0 s | 52 m |
| 1.4 s | 49 m |
| 1.8 s | 51 m |
| 2.2 s | 46 m |
| 2.6 s | 39 m |
| **3.0 s** | **31 m** |
| 3.4 s | 48 m |
| 3.8 s | 54 m |

*Illustrative values for eight of the possible times. The adversary wants to minimize distance.*

An ordinary PPO adversary might select 2.2 seconds and learn from the resulting 46 metres. A privileged teacher can examine the alternatives and discover that waiting until 3.0 seconds would have been substantially more effective.

We could construct a soft teaching distribution.

$$
q(\tau\mid s_0)=
\frac{\exp(-D_\tau/\beta)}
{\sum_{\tau'}\exp(-D_{\tau'}/\beta)}
$$

Here $D_\tau$ is the runner’s final distance given announcement time $\tau$, and $\beta>0$ controls the concentration of the distribution. We could convert it into a conditional probability of announcing at the current time, given that the rival has waited until now, by dividing that time’s probability by the remaining probability mass.

The student must subsequently make decisions using only its ordinary observations.

**The simulator already supplies the counterfactual outcomes.** Unlike the hurdle diagnosis problem, we don’t need to invent a teacher capable of reasoning about what went wrong.

| Adversary | Learning mechanism |
|---|---|
| Standard PPO | Chosen timing and resulting reward |
| Hard imitation | Imitate the best hindsight timing |
| Soft distillation | Learn the relative quality of alternative timings |
| PPO + distillation | Combine experienced rewards with hindsight supervision |
| Time-only distilled agent | Determine whether physical observations actually matter |

The teacher possesses information about the future that the student may be unable to infer. Account for the computational cost of generating all alternative outcomes. Construct targets only from training starts. Keep the original challenge outcomes out of training and model selection.

This is closest to **hindsight policy distillation**. It would extend the existing rival experiment, which deliberately reveals only the selected outcome to PPO.

**Assessment.** Very high experimental feasibility and exceptionally clean controls.

### Idea 3 — The Delayed Olympics

**Can an athlete learn to compensate for delayed sensory information by observing its undelayed self?**

Suppose the athlete must control its body using observations that are slightly outdated.

| Athlete | Proposed observation delay |
|---|---:|
| Normal | 0 ms |
| Slightly delayed | 50 ms |
| Delayed | 100 ms |
| Severely delayed | 200 ms |

Our [Academy biped](https://github.com/waseem-m/the-impossible-olympics/blob/olympic-academy/extras/academy/PROTOCOL.md) makes 125 decisions per second. A 200 ms delay therefore corresponds to 25 control decisions. For delays that fall between decision ticks, record the actual delay used.

During training the student observes delayed information. The teacher observes the actual current physical state. Both are evaluated along the student’s trajectory. The student receives a distillation signal from the better-informed controller.

$$
\mathcal L_{\mathrm{distill}} =
D_{\mathrm{KL}}\left(
\pi_{\mathrm{teacher}}(\cdot\mid o_t)
\parallel
\pi_{\mathrm{student}}(\cdot\mid o_{t-k})
\right)
$$

A particularly interesting variant would give the student a short history of observations and its own recent actions. It could potentially learn to predict its present condition.

Sensory latency is a genuine robotics problem. It also creates an intuitive demonstration for our Interactive Arena. Imagine asking the audience the following question.

> How much reaction delay can an Olympic athlete tolerate before it becomes unable to run?

Then let someone adjust the delay live. Compare an ordinary athlete against one trained specifically to compensate for delayed observations. Include a delay-trained PPO baseline with the same history so we can isolate what the teacher adds.

This overlaps with the DelayOPSD direction raised in the earlier discussion. The specific paper still needs independent verification before we rely on it.

**Assessment.** Very strong engineering and presentation value. The underlying research direction would require further literature review.

### Idea 4 — The Blind Athlete

**Can an athlete learn to understand the environment without being explicitly told its physical parameters?**

Some of our policies explicitly observe the current gravity, friction and motor-strength indicators. Other controllers already operate without those channels. That creates an opportunity to investigate whether these environmental sensors are necessary.

| Information, where applicable | Teacher | Student |
|---|:---:|:---:|
| Joint positions | Yes | Yes |
| Joint velocities | Yes | Yes |
| Body orientation | Yes | Yes |
| Previous actions | Yes | Yes |
| Gravity coefficient | Yes | No |
| Surface friction | Yes | No |
| Motor efficiency | Yes | No |
| Water current | Yes | No |

The teacher can exploit the true simulator parameters. The student must infer their effects from how its body responds to its actions.

This connects closely to [Rapid Motor Adaptation for Legged Robots](https://arxiv.org/abs/2107.04034) and [Learning by Cheating](https://proceedings.mlr.press/v100/chen20a.html), which explore adaptation and learning with privileged information.

**Could the athlete recognize that it is on ice after taking a single step?**

We could measure time until successful adaptation, distance lost after a physical change, number of steps needed to recover, performance under unseen physics and whether the student’s internal representation encodes physical parameters.

A short observation-action history would be important because a single physical pose may be compatible with several environments. Our original project already investigates unexpected changes in physics. This extension asks a deeper question about **what information is necessary to adapt to those changes**.

**Assessment.** One of the strongest options for connecting distillation to our original scientific contribution.

### Idea 5 — The Olympic Decathlete

**Can a single generalist athlete inherit the abilities of multiple specialists?**

We already have an unusually valuable resource in this project, a collection of trained specialist policies. For example, we have bipeds specializing in normal running, Moon running, ice running, weak-leg running, changing physics, hurdles, adaptive jumping and different Academy skills.

Instead of always maintaining separate specialists, we could attempt to consolidate them into a single athlete.

```mermaid
flowchart TD
    A[Sprint specialist] --> F[Generalist training]
    B[Hurdle specialist] --> F
    C[Ice specialist] --> F
    D[Recovery specialist] --> F
    E[Jump specialist] --> F
    F --> G[One Olympic athlete]
    G --> H[Unseen combinations of challenges]
```

This is an established policy-distillation direction. The original [Policy Distillation](https://arxiv.org/abs/1511.06295) work explicitly investigated consolidating multiple expert policies into a single student.

I would test whether the generalist can solve **combinations of skills that no individual specialist has encountered**.

| Training expertise | Unseen competition |
|---|---|
| Running on ice + jumping | Ice hurdles |
| Running on the Moon + jumping | Lunar hurdles |
| Weak-leg running + jumping | Impaired hurdle race |
| Disturbance recovery + sprinting | Sprint under repeated pushes |

This would require a common observation representation and compatible motor interfaces for each body. Initially I would restrict it to one morphology.

Five comparisons would be useful.

1. Direct multitask PPO.
2. Sequential curriculum learning.
3. Specialist policy distillation.
4. Distillation followed by multitask PPO.
5. A controller that explicitly switches between specialists.

A related approach worth considering is [Kickstarting Deep Reinforcement Learning](https://arxiv.org/abs/1803.03835), which uses teacher policies to guide learning.

**Assessment.** Extremely natural for the existing project, particularly as we add more Olympic sports. This is primarily multi-teacher policy distillation.

### Idea 6 — Learning from the referee

**Can a detailed explanation of the competition rules help the athlete learn more effectively than a scalar score?**

This is one of my favorite SDPO-inspired ideas specifically for our current Academy.

Under the [Academy evaluation protocol](https://github.com/waseem-m/the-impossible-olympics/blob/olympic-academy/extras/academy/PROTOCOL.md), a successful jump requires several conditions.

- Prior foot contact with the ground.
- At least 80 ms of qualifying flight spanning the first torso crossing.
- At least 1.5 cm of whole-body ground clearance during that flight.
- Complete passage of the obstacle.
- No obstacle contact.
- Successful foot landing within 250 ms of the end of that flight.
- An additional 200 ms without falling.

These are rich, structured feedback signals. Imagine four athletes receiving the same unsuccessful jump result.

| Athlete | Actual problem |
|---|---|
| A | Hit the hurdle with its trailing foot |
| B | Cleared the hurdle without qualifying flight |
| C | Jumped successfully but fell upon landing |
| D | Failed to reach the hurdle before timeout |

The same binary judgment conceals four fundamentally different problems. We could convert the referee’s evaluation into a structured feedback vector.

$$
f = \begin{bmatrix}
\text{approach completed} \\
\text{takeoff verified} \\
\text{flight duration} \\
\text{minimum clearance} \\
\text{collision location} \\
\text{landing verified} \\
\text{post-landing stability}
\end{bmatrix}
$$

The interesting study would compare how we use the **same underlying information**.

| Method | How the referee’s information is used |
|---|---|
| Sparse PPO | Pass or fail |
| Reward-shaped PPO | Weighted numerical bonuses |
| Auxiliary prediction | Predict individual evaluation outcomes |
| Feedback-conditioned distillation | Learn corrective action distributions from the detailed feedback |
| Counterfactual teacher | Identify improved actions through corrective simulation |

This directly tests the value of distillation against conventional reward engineering.

The critical challenge remains producing an effective corrective teacher. A network given a vector describing its mistakes does not automatically know how to correct them. We could train it using successful and unsuccessful examples, paired improvements or repeated attempts.

**Assessment.** Perhaps the strongest opportunity for investigating the central scientific idea behind SDPO in conventional RL.

### Idea 7 — Learning from the future objective

This idea emerges directly from our [competitive hurdles investigation](extras/sprint80/README.md). Recall the three objectives, Safe, Fast and Win. The different objectives produced very similar aggregate win rates.

What if we instead train an athlete that can adopt different strategies depending on the desired outcome?

| Competition instruction | Desired behavior |
|---|---|
| Finish safely | Conservative jumping |
| Finish within 21 seconds | Moderate risk |
| Finish within 19 seconds | Aggressive acceleration |
| Beat a particular opponent | Opponent-dependent strategy |
| You are currently leading | Reduce unnecessary risk |
| You are currently losing | Accept greater risk |

Our existing trajectories contain information about the actual outcomes achieved. We could train a conditional policy using those outcomes, asking it to reproduce behavior associated with particular combinations of speed and success. A strategy based on current race position would also require a live observation of the standings.

This is related to [Upside-Down Reinforcement Learning](https://arxiv.org/abs/1912.02877), where policies learn to follow commands specifying desired returns and time horizons.

We could subsequently distill selected strategies into specialized competition controllers. However, I would initially investigate outcome-conditioned learning on its own. Distillation would only be justified if we need to remove the additional conditioning or consolidate policies.

**Assessment.** Interesting independent RL extension, relatively weak justification for specifically using SDPO.

## 3. A particularly interesting combined idea — Train with a coach, compete alone

Consider combining the referee and second-attempt approaches. During training, the athlete is allowed to receive coaching between attempts. During evaluation, it must compete entirely independently.

| Training | Competition |
|---|---|
| Multiple attempts | One attempt |
| Detailed referee feedback | Ordinary observations |
| Access to previous performance | No previous race information |
| Corrective practice | Frozen policy |
| Feedback-conditioned teacher | Independent student |

> Can an agent trained with the opportunity to understand and correct its own mistakes outperform an agent that receives the same amount of experience through ordinary reinforcement learning?

This is particularly attractive because it allows several meaningful outcomes.

- The coach improves the second attempt, and the student retains the improvement.
- The coach improves the second attempt, but the knowledge cannot be distilled.
- The coach helps only on previously encountered courses.
- Conventional reward shaping performs equally well.
- The additional simulation budget would have been better spent on ordinary PPO.

All of these would be scientifically informative.

## 4. How I would rank the opportunities

These are preliminary supervisory judgments on a scale of ten. Research potential reflects the quality of the question. Publication novelty remains unverified. The table includes the earlier [roadmap ideas](ROADMAP.md) for comparison.

| Integration | Feasibility | Research potential | Presentation appeal |
|---|---:|---:|---:|
| Previous-policy Memory Coach | 9 | 7 | 8 |
| Adversarial timing distillation | 9 | 8 | 8 |
| Learning from the referee | 6 | 10 | 9 |
| The Second Attempt | 6 | 9 | 10 |
| Delayed Olympics | 8 | 7 | 9 |
| Blind Athlete | 8 | 8 | 9 |
| Olympic Decathlete | 7 | 8 | 10 |
| Counterfactual successful retries | 7 | 9 | 10 |
| Failure-driven curriculum | 6 | 9 | 9 |
| Outcome-conditioned athlete | 7 | 7 | 8 |

## 5. What I would avoid

There are several places where I would resist introducing distillation merely for the sake of using it.

- **Swimming reward exploitation.** Correcting the reward already provides a direct solution to the identified problem.
- **Ordinary sprint training.** We haven’t established a reason that a privileged teacher would provide additional value.
- **Cross-body imitation.** Transferring motor commands between a mechanical cat and a biped introduces substantial representation and morphology problems.
- **Distilling every successful trajectory.** Success may depend on favorable initial conditions or random exploration.
- **Distilling an agent into an identical copy with identical observations.** Without a meaningful information or capability advantage, the teacher has little corrective knowledge to offer.

## 6. My recommendation

I would preserve three independent research directions.

### A. The most straightforward experiment

**Memory Coach versus Refresher Coach.** A controlled extension of our existing Academy study with a clear question about knowledge retention.

### B. The most immediately actionable new opportunity

**Adversarial timing distillation.** Our simulator already generates the alternative outcomes needed to construct a privileged teacher. This makes it an attractive environment for testing the value of richer supervision before attempting complex motor control.

### C. The most ambitious research direction

**Learning from the referee through repeated attempts.** This is where I would investigate the potential to transfer the original SDPO concept to conventional continuous-control RL using small neural networks, structured numerical feedback and no language model.

The fundamental question I find most interesting is the following.

> **When an environment can explain why an agent failed, is it more effective to convert that explanation into rewards, additional practice, or corrective action supervision?**

That question could eventually extend well beyond The Impossible Olympics.
