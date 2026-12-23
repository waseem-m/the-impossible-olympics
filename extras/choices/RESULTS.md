# The rival studies the races it never ran

**12 paired PPO training seeds · 1,024 new Relay starts · 512 Switch starts · 32,256 simulated alternatives**

A timing rival gets one chance to announce a motor fault. Its goal is to make the runner cover as little ground as possible. During practice, what if the rival could replay every call it missed? Could it then make better decisions in an ordinary race?

Yes, **for the deterministic rival facing the athlete it practised against**. The feedback student took another 1.39 m from Relay compared with the rival it learned from. The lead survived extra PPO practice and a direct optimizer with access to all the same alternative outcomes. The benefit disappeared under unadjusted stochastic deployment. The student was also far worse than a tuned timer against a different runner.

[Protocol](PROTOCOL.md) · [Frozen policies](evidence/locked/selection.json) · [Paired estimates](evidence/summary/primary.csv) · [All 19 choices and references](evidence/summary/summary.csv) · [Paired races](evidence/summary/games.csv) · [Film](films/The_Rival_Rewinds.mp4)

![Three paired improvements, uncertainty, changes in race outcomes and mean metres](figures/gains.png)

## What did the rival teach itself?

The two players never collide. One runs. The other observes the clock, torso height and lean, horizontal, vertical and angular velocity and the two foot-contact flags. From 1.0 to 8.6 s it can wait or announce, every 0.4 s. At 9.0 s an announcement is compulsory if the runner is still racing. The athlete gets 2 s of advance warning. Its left motors then deliver 35% for 7 s. A fall freezes the distance through the 20 s finish.

At a given unannounced pose, rewarding only the chosen time hides what waiting might have accomplished. On practice starts we run all 21 options independently from reset. Up to the decision, the physics and actor state are identical. Compute each candidate's final distance and work backwards. For a snapshot of this student, let *p* be its chance of calling now, *D* the distance if it does and *W* the expected distance if it waits and follows that snapshot. The teacher's advice is

```text
q(call now) = sigmoid(logit(p) + (W − D) / 8 metres)
```

If waiting would let the athlete run 8 m farther, the odds of announcing now multiply by e. At an inactive step all remaining probability goes to the terminal outcome. Refresh the advice every eight full updates. Fit by binary cross-entropy, weighting each reading by the chance of arriving there uncommitted under the snapshot. Stop gradients through the teacher and its reach weights. During an actual game the student needs only its two-layer, 32-unit policy and 27 observations. No future score, reset identifier or teacher is passed to it.

This is a numerical version of learning from privileged feedback. [Hübotter et al.](https://proceedings.mlr.press/v306/hubotter26a.html) inspired the feedback idea. The odds update has a closer mathematical connection to the relative-entropy improvement in [Abdolmaleki et al.](https://arxiv.org/abs/1806.06920). Neither paper is evidence for our task. Our algorithm is a research extension of course PPO and the course treatment of finite returns and exploration. The [first screen](PILOT.md), [refinement](REFINE.md) and [combination screen](FOLLOWUP.md) explain the choices. This study uses neither text reasoning nor joint adversarial training.

## Primary effects

The parent is the trained state-aware PPO rival from the [independent timing study](https://github.com/waseem-m/the-impossible-olympics/pull/10). Every parent produced a feedback student and each of its matched controls. Scores compare *the same start* for the same training seed. The unit of algorithm replication is the seed. The 12,288 pairings are not independent training runs.

| Advantage of feedback | Mean reduction | Paired 98.33% interval | First 4 parents | Other 8 |
|---|---:|---:|---:|---:|
| Against its original PPO parent | 1.39 m | 0.77 to 2.02 | 1.39 | 1.38 |
| Against 320 further PPO rollouts | 0.65 m | 0.10 to 1.21 | 0.91 | 0.52 |
| Against exact expected-distance gradients | 1.01 m | 0.39 to 1.61 | 0.96 | 1.03 |

The original deterministic rule chooses the more likely available action, with ties waiting. All three differences were positive in each of 12 seed averages. We resampled 12 seeds and 1,024 reset keys independently in 24,000 paired draws and used 1/120 and 119/120 quantiles for each of three comparisons. The first four parents informed the earlier practice screens. No results from this exam informed student design.

The advantage over extra PPO was modest. Both rivals chose the same outcome on **8,183 of 12,288** pairings. Feedback shortened 2,584 runs and lengthened 1,521. Relay survived 21.87% of games with Feedback and 21.72% with extra PPO. Post-restoration distance over two seconds was 1.42 m for both to two decimals, retaining the last position after a fall. Extra PPO is close on both of those safety outcomes.

## Which part matters?

| Policy or reference | Relay distance | Switch distance | Relay survival | Relay distance if calls shuffled |
|---|---:|---:|---:|---:|
| Tuned timer for each runner | 45.94 m | **25.72 m** | 59.8% | 45.94 m |
| Original PPO | 37.69 | 43.65 | 24.9% | 47.51 |
| Extra PPO | 36.95 | 43.68 | 21.7% | 47.68 |
| **Feedback with reach weights** | **36.30** | 42.80 | 21.9% | 47.87 |
| Exact gradient | 37.30 | 43.69 | 22.2% | 47.49 |
| Feedback, then exact gradient | 36.62 | 43.75 | 19.7% | 47.56 |
| Impossible best call in hindsight | 24.54 | 11.94 | — | — |

* **Timing and pose go together.** Reassign the student's [actual timing histogram](evidence/summary/counts.csv) uniformly across starts in expectation. Relay gains 11.58 m. With time alone, the feedback student leaves 45.94 m. Copying only the single best time per reset leaves 37.97 m. Feedback without reach weighting leaves 36.37 m. The small difference from 36.30 m gives little reason to credit weighting alone.
* **The win needs practice.** At 64 updates the feedback student leaves 37.25 m, against 37.41 m at the equivalent input count for PPO. At 256 updates feedback leaves 36.30 m. Restarting Adam during exact optimization leaves 37.32 m, close to 37.30 m without a restart. Combining objectives improves on either exact control but falls short of the feedback student's deterministic performance.
* **The second opponent changes the problem.** Switch ran 42.80 m, 0.85 m less than against the parent. Yet it ran **17.08 m farther** than against a runner-specific timer already chosen on practice. Even shuffling the student's own times would have shortened the race by 1.29 m. Switch is an untrained opponent for this comparison. Its timer is a deliberately strong reference that had its own practice data. A [separate study](BOTH.md) lets the rival study both opponents.

## Where the gain reverses

![Deterministic feedback wins, raw sampling reverses the pattern, sharpening probabilities rescues much of the loss](figures/deployment.png)

| Policy | Choose | Sample the raw policy | Sample at a practice-selected temperature | Raw law picks the deterministic time |
|---|---:|---:|---:|---:|
| PPO | 37.69 | 37.93 | 37.69 | 88.2% |
| Extra PPO | 36.95 | 37.09 | 36.95 | 91.5% |
| Exact gradient | 37.30 | 37.31 | 37.31 | 97.3% |
| Feedback | **36.30** | 40.24 | **36.36** | 47.7% |
| Feedback, then exact gradient | 36.62 | **36.77** | 36.62 | — |

Per-step probabilities compound into a distribution over 21 possible calls. We integrated this law exactly, including the absorbing deadline. Soft advice can preserve uncertainty even when the ordering of actions gets better. Drawing from the raw feedback policy gives back 2.31 m to Relay relative to drawing from the parent. Direct optimization at temperature one targets this expectation, so it is a different objective from the deterministic exam. A practice-selected temperature of 0.1 sharpens the feedback policy without changing a single deterministic choice.

In a [separate sensitivity analysis](CUT.md) proposed after the primary scores, we allowed each method to tune the threshold of its decision on practice. Changing only this number left the three gaps at 1.38, 0.68 and 1.01 m on the same Relay block. See [all thresholds](evidence/cut/fit/practice.csv) and [paired effects](evidence/cut/exam/effects.csv). These are descriptive checks, not additional primary tests.

## What did it cost?

* The full-information comparison shares 768 practice races × 21 times = **16,128 terminal scores** originally purchased by the timing study. Of 15,360 possible nonterminal input slots, 15,325 are active. Each 256-pass student gets 3,932,160 padded inputs. Feedback and exact students have the same optimizer family, 256 updates and full table access. A zero-tilt check reproduced the actor. This is the cleanest comparison for the form of learning signal.
* The extra PPO rival takes 655,360 further stopping decisions and 15,360 minibatch updates, also 3,932,160 input presentations across six epochs. It receives about 39,889 terminal scores, with repeats. Conventional PPO needs a critic and never sees unchosen outcomes in a decision. The [budget extension](FEEDBACK_BUDGET.md) isolates how much new information matters. Equal presentation count alone cannot match information or wall time.
* Training from the existing table took 20.81 s on the laptop RTX 5090 for 60 single-objective and 24 staged runs together. This includes 14.30 s of the single-objective optimizer. The 12 PPO continuations used about 1,342 process seconds on CPU. Their 80-rollout checkpoints are included in the longer runs. The [training log](evidence/training/curves.csv.gz), [per-parent costs](evidence/locked/costs.csv) and [device record](evidence/training/teaching/receipt.json) retain actual costs. A faster table learner still needs the table.
* [Relay](evidence/field/leg.json) and [Switch](evidence/field/all.json) cost 71,575,191 new physics-control decisions across 32,256 independent simulated alternatives, about 27,489 process seconds. All [3,072 independent games](evidence/played/receipt.json) agreed on the live call, whole trajectory digest, distance and recovery. They added 2,569 process seconds. These checks and all runs use development data. The original championship and original rival challenges are unchanged.
