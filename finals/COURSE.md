# What an RL student should be able to defend

The method boundary covers the [2027 Haifa course](https://teddylazebnik.com/academia/courses/haifa-rl-2027.html), [2026 Haifa course](https://teddylazebnik.com/academia/courses/haifa-rl-2026.html) and [ACML course](https://acml.teddylazebnik.com/rl-course/). Haifa's [project brief, pp. 1–3](https://teddylazebnik.com/files/haifa_rl_course/final_project.pdf) sets the assessment criteria. The sites do not publish a point split among the three project criteria in the supplied material.

The audit used the original Haifa PDFs and website guide supplied with the project. Direct retrieval of the Haifa pages and [lecture 9.pdf](https://teddylazebnik.com/files/rl_course/9.pdf#page=44) was unavailable during this review. Its pp. 44–46 were identified by the project owners. Independently, the [ACML policy gradient slides](https://acml.teddylazebnik.com/rl-course/slides/ACML_RL_Lecture10_Policy_Gradients_and_Actor-Critics.pdf#page=35) explicitly cover continuous Gaussian actions on pp. 35–36. The method therefore does not depend on access to the Haifa deck. The [Haifa summary](https://teddylazebnik.com/files/haifa_rl_course/course_summary.pdf#page=9) covers PPO and GAE on pp. 9–11.

## From the course to the code

| Course concept | What happens here | Evidence |
|---|---|---|
| State, transition, termination, reward, return | Specify a finite-horizon decision problem. The clock disambiguates stages, gauges reveal the current physical world and the terminal value is zero. Total undiscounted travel equals the score in metres. | [ACML 3](https://acml.teddylazebnik.com/rl-course/lecture-03/), [arena.py](core/arena.py) |
| Exploration and exploitation | Draw six Gaussian commands during learning. Learn six noise scales. Use bounded means for the races. Test three initial spreads, saturation, sampled actions and mean actions. | [ACML 2](https://acml.teddylazebnik.com/rl-course/lecture-02/) motivates the question, [ACML 10, pp. 35–36](https://acml.teddylazebnik.com/rl-course/slides/ACML_RL_Lecture10_Policy_Gradients_and_Actor-Critics.pdf#page=35) specifies the distribution. See [exploration.py](exploration.py). |
| Function approximation | Separate two-layer tanh networks for the action mean and state value. Fixed physical units preserve the same interpretation at evaluation. | [ACML 7](https://acml.teddylazebnik.com/rl-course/lecture-07/), [ACML 8](https://acml.teddylazebnik.com/rl-course/lecture-08/), [learning.py](learning.py) |
| Monte Carlo policy gradients | Multiply the score of the joint raw action by reward-to-go. Subtract the estimated state value in a separate arm. Use a frozen-policy test to measure the gradient variance directly. | [ACML 10, pp. 16–18, 29–31](https://acml.teddylazebnik.com/rl-course/slides/ACML_RL_Lecture10_Policy_Gradients_and_Actor-Critics.pdf#page=16), [learning.py](learning.py), [variance.py](variance.py) |
| Temporal difference and actor–critic | Estimate the contribution of one decision from its reward and the change in predicted remaining value. Test full batches and more frequent small updates. | [ACML 10, pp. 29–31](https://acml.teddylazebnik.com/rl-course/slides/ACML_RL_Lecture10_Policy_Gradients_and_Actor-Critics.pdf#page=29), [cadence.py](cadence.py) |
| PPO and generalized advantage estimation | Estimate advantages by summing decaying TD errors. Limit the incentive to increase the likelihood ratio too far in the favorable direction. Verify a real sample's ratio. | [Haifa summary, pp. 9–11](https://teddylazebnik.com/files/haifa_rl_course/course_summary.pdf#page=9), [audit.py](audit.py), [trainer](learning.py), [SB3 implementation](vendor/stable_baselines3/ppo/ppo.py) |
| Reward specification and horizon | Measure the distinction between surviving, travelling and alternating foot support. Test an additional reward for sustained support changes after actual progress on a separate biped. | [Haifa structure, reward design](https://teddylazebnik.com/files/haifa_rl_course/course_structure.pdf), [walker](walk.py), [steps](steps.py) |

### Why the policy is stochastic even though the film repeats exactly

If a policy samples a raw command of 1.44, the motor receives at most 1. At evaluation the implementation uses the bounded mean. In training the density ratio uses the raw 1.44. Replacing it by 1 in the density would credit a different event. This is independent of the second use of clipping in PPO, which applies to a ratio of joint densities. The ratio is positive. For a positive advantage the objective stops improving when the ratio goes above 1 + ε. For a negative advantage it stops improving below 1 − ε. This does not force all ratios into a hard interval. See [the worked example](audit.py).

A value baseline is learned from actual returns in one Monte Carlo arm. At a fixed state the expected score of an action under its own policy is zero, so a state-only subtraction has zero expected gradient contribution. Its effect on finite-batch scatter depends on the prediction. That is why the analysis measures the two gradients on common samples. Lower gradient scatter alone cannot establish higher return.

### Which alternatives fit the action space?

Tabular learners would require many arbitrary bins for a moving body. Standard [DQN](https://acml.teddylazebnik.com/rl-course/lecture-08/) chooses among discrete actions. Five levels on each of six motors already imply 15,625 joint settings. A restricted menu changes the control problem. Four Gaussian methods let us ask about the learning rule while preserving the motors. The amount of optimization per sampled decision remains a real difference. Read [the comparison protocol](design/ALGORITHM_COMPARISON_PLAN.md) and [the fresh-update check](design/COMPARISON_CHOICE.md) together.

## What belongs to the environment, analysis and implementation

- The randomized lanes generate physical transitions. Each policy controls one body. The schedule has no trainable component and can neither inspect actions nor choose difficult opponents. The Live modes with hurdles or manually commanded events are separate illustrations with information limits. A time-based flat course is the setting for the main state argument.
- A replay copies positions, velocities and other simulator state before an action. A branch runs an already frozen controller under one of two prescribed physical futures. The four-cell arithmetic, complementary races and episode summaries are evaluation design. No algorithm learns from the branches.
- The biped adds a different body, objective, discount and clock. Fixed input divisors, reward units, initial weights and step-size schedules are documented design choices. A continuation loads an earlier PPO checkpoint. The older leg-sharing demonstration reuses one actor for two parts of a joint action. In the partner demonstration a deterministic leg becomes part of the environment. Neither contributes a new RL update rule to the study.
- MuJoCo, Gymnasium, PyTorch, Stable-Baselines3, CPU processes, hashes, media playback, hand-drawn overlays and generated scenery support the experiment. They do not extend the course's RL method list. No outside algorithm, downloaded policy, motion library, imitation target, curriculum search or learned dynamics model supplies actions to the new study.

## Where to demonstrate understanding

| Question an examiner can ask | Report pages | Classroom demonstration | Reproducible check |
|---|---|---|---|
| Why omit horizontal position? What is hidden at test time? | 3–4 | States, actions and rewards | [Simulator](core/arena.py) and [indicator test](gauges.py) |
| Why can identical actions deserve different updates? | 5 | Practice tape and one real PPO update | [Decision 22](generated/tables/one_decision.csv) and [ratio](generated/tables/policy_ratio.csv) |
| Could the other methods have won with different tuning? | 6–9 | Method vote, algorithm race and spread comparison | [Wider search](generated/tables/mc_extended_rates.csv), [PPO changes](generated/tables/components_seed.csv) |
| Is switching practice an advantage? | 10–13 | Reverse race, controller swap and replication | [Worked example](DATA.md), [independent simulator replay](tools/replay.py) |
| Can a high reward hide an undesirable gait? | 14, 16–19 | Upside-down sprint, leg experiment and three-reward replay | [Gait rule](steps.py), [reward calculation](credit.py) |
| How much transfers to a new robot or task? | 15, 18, 20 | Public track and foot-grip checks | [Benchmark procedure](diagnostics.py), [friction intervention](grip.py) |

## Grading checklist

1. **Problem formulation** is traceable to the [state transition code](core/arena.py), [training and test design](design/DECISIONS.md), [schedule checks](core/checks.py) and [controller branches](crossed.py). Explain why the last 40 recovery steps mean a difference between two cuts.
2. **Algorithm choice** is tested by four tuned course recipes, a separate test of update frequency, exploration and the value baseline. Keep the four-method race separate from the three training schedules.
3. **Implementation quality** includes seeded training, explicit checks on the installed library and gradients, independent replay, unit tests, compact records, exact checkpoints, versioned source and instructions for offline analysis. All screenshots use real trajectories. The report states the limits of causal and benchmark interpretations.

The 15-minute demonstration and editable report use a team-neutral voice. Authorship and individual contributions are deliberately unassigned. The authors should add their own names and accurate roles before submission. No external upload or submission is part of this build.
