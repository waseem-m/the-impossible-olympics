# The Impossible Olympics — Roadmap

**15 December 2026 · The Olympians · University of Haifa**

How do the rewards, practice conditions and information we give an athlete change what it learns? Each event should let the audience predict an outcome and then see the evidence.

| Order | Milestone | Status | Main question |
|---|---|---|---|
| 1 | Competitive hurdles | In progress | Who wins when speed and clearance both matter? |
| 2 | Interactive Arena | Required for 31 December | Which compatible athletes can we race side by side? |
| 3 | Scientific review and presentation | Required for 31 December | Which claims can we defend and demonstrate in 15 minutes? |
| 4 | The Olympic Academy | Post-course | Does teaching component skills first help? |
| 5 | Adversarial opponents | Post-course proposal | Can a rival learn when a runner is vulnerable? |
| 6 | Additional Olympic sports | Post-course, events open | Which new decisions should athletes learn? |
| 7 | Self-distillation for PPO | Optional, last priority · after the presentation unless time permits | Can athletes learn from their own earlier policies or failed attempts? |

**31 December 2026 presentation.** Prepare the Arena and the talk in parallel while the hurdles study wraps up. If time runs short, use the strongest verified results already available. Protect live audience participation and rehearsal time. Resume milestones 4–6 after the course. This roadmap records priorities and does not start implementation.

## 1. Competitive hurdles

**Why this matters.** On 100 varied courses the same cat cleared all seven hurdles 67 times with accurate readings and 83 times with a constant 40 cm reading. Among 54 mutual successes, the accurate reading led at the last hurdle 51 times. A clearance leaderboard and a race can reward different behaviours. These are retrospective seventh-hurdle results, not 80 m finish times.

**Plan.** Race over 80 m with seven solid hurdles. The fastest legal finisher wins. Retain disqualifications and races with no winner. Compare rewards for clearance, speed and winning against frozen opponents. Separate changing the reading of a trained policy from training a runner without height information. Vary spread at fixed mean height. Examine take-off, flight, horizontal speed, trailing clearance and landing before attributing a delay to jump height.

**Decision.** Compare legal finishes by time across all starts, paired wins and losses, and timing where both qualify. Show variation across training seeds. Keep cats and bipeds separate for scientific conclusions. Do findings transfer to new courses and opponents?

[Race design and retrospective analysis](https://github.com/waseem-m/the-impossible-olympics/pull/3) · [Existing jump rules](extras/METHODS.md)

## 2. Interactive Arena

**User goal.** Choose an environment, then race any compatible trained agents side by side. Try a sprint specialist against a hurdle specialist on a flat track, or a cat against a biped. Preserve historical checkpoints so an athlete can race its earlier self.

**Classroom version for 31 December.** Let the audience pick the runners and predict a winner. Support both matchups above on a common running track. Let the presenter select a physics preset, start the race and replay the finish with a visible result. Ask what changed when the same runners race again under different conditions.

**Proposed rehearsal targets.** By 25 December, run both matchups end to end. By 28 December, test on the presentation laptop without internet and save a video fallback. On 29–30 December, rehearse the audience choice, race and result within the 15-minute talk. If time is tight, reduce the roster and presets first.

**Post-course expansion.** Offer a desktop app or website. Choose event, athletes, distance or duration, gravity, friction, motor strength, obstacles, disturbances, seed and scoring. Include synchronized playback, pause, slow motion, replay, camera controls, audience choices and optional tournaments. Show only metrics meaningful for the selected bodies and event.

**Fairness.** Give each athlete its own body and controller in independent lanes with the same course, world settings, start signal and simulated clock. Match physical conditions even when control frequencies differ. Explain incompatible selections and record sensor defaults. Save the configuration and policy versions for replay. Label cross-body contests as exhibitions unless the comparison supports a specific scientific claim.

**First acceptance check.** Reproduce both requested matchups from saved configurations with synchronized timing and visible finish rulings. Platform choice remains open.

## 3. Scientific review and presentation

**Aim.** Give the audience a prediction to make, a race to watch and a result they can interpret. Candidate stories include swimming reward exploitation, hurdle speed versus safety and the switching-practice result that failed to replicate.

**Review.** Link each claim to its data, filters, scoring code and limitations. Separate demonstrations from evaluation, starts from training seeds, and exploratory findings from independent confirmation. Check course coverage against both Haifa semesters and ACML. Attribute linked readings. Justify external methods separately and compare them with course baselines. The brief encourages research-informed choices without blanket authorization.

**Delivery.** Select the strongest evidence for the 8–20 page report excluding references. Keep technical supplements separate. Verify contribution credits, reproducibility instructions and the 15-minute presentation. Rehearse an offline fallback for live demonstrations.

[Course mapping](finals/COURSE.md) · [Classroom materials](finals/SCREENING.md) · [Project brief](https://teddylazebnik.com/files/haifa_rl_course/final_project.pdf)

## 4. The Olympic Academy

**Original idea.** Teach an athlete to run, recover balance after a drop, jump vertically, then run hurdles. Does breaking a difficult event into skills help the athlete learn faster or perform better with the same amount of practice?

Earlier champions inherited several checkpoints. That history motivates the question. It cannot establish whether staged training beats learning the final event directly. A vertical jumper could learn to stop before take-off. A specialist might forget how to sprint. Both are useful outcomes to investigate.

### Candidate progression for a biped

The following order is a proposal. It moves basic balance earlier and adds a running jump to test transfer from a stationary jump. Keep the original running-first idea available for comparison.

| Stage | Practice | What to measure and why |
|---|---|---|
| 1. Stand | Start from small variations in posture | Upright time establishes basic control. |
| 2. Recover | Apply pushes, tilt the start or use bounded drops | Measure stable recovery and time to regain balance. Check whether normal fall termination ends the task prematurely. |
| 3. Walk | Move on level ground | Track sustained forward progress and alternating support. |
| 4. Sprint | Increase the emphasis on speed | Establish a pre-jump speed and fall-rate baseline. |
| 5. Jump vertically | Reach different target heights and land | Measure height error and stable landings. Test whether this skill later encourages braking. |
| 6. Jump in stride | Jump at a marker while running | Measure approach and exit speed and recovery of the next stride. |
| 7. Clear a low bar | Use one collidable obstacle | Learn take-off timing and verify trailing-limb clearance. |
| 8. Clear higher bars | Increase obstacle height | Track collisions, safe landings and speed loss. |
| 9. Adapt | Vary height, order and spacing | Test whether readings guide useful adjustments on unfamiliar courses. |
| 10. Race | Run the full competitive event | Score legal finish times and wins against common opponents. |

### Coaching strategies to compare

| Team | Practice schedule | Question |
|---|---|---|
| Sink or Swim | Train directly on the final event from scratch | What can the same budget buy without preparation? |
| The Academy | Carry learned weights between successive skill stages | Do component skills transfer? |
| The Apprentice | Progress from easy to difficult hurdles | Is changing difficulty alone enough? |
| The All-Rounder | Mix component skills throughout training | Does variety help without a fixed order? |
| The Graduate | Revisit earlier skills during staged training | Can rehearsal reduce forgetting? |

**First useful comparison.** Start with direct training, sequential skills and progressive hurdles. If vertical jumping appears to help or hurt, repeat the curriculum without that stage and give its time to running jumps. Treat mixed practice and rehearsal as follow-ups. A hierarchy of separate controllers would be a different study.

**Fairness and records.** Match body, PPO architecture, final scoring, tuning opportunities and total simulator decisions, counting every pretraining stage and rehearsal. Record initial weights, optimizer resets, stage budgets and advancement rules. Compare independent paired seeds on fresh common starts. At equal decision counts, evaluate every skill without updating weights. Plot checkpoints against skills to show acquisition, retention and forgetting. Report learning speed, final qualification, finish times, transfer and compute cost. Keep failures and distinguish a promising checkpoint from a repeatable training procedure.

## 5. Adversarial opponents

**Idea.** Freeze a biped and train a PPO rival to choose when to announce one weak-leg interval. The proposed 20-second event gives two seconds of warning, then seven seconds at 35% left drive. Only timing changes. The rival sees the clock, torso motion and foot contacts.

**Test.** Compare the usual schedule, random timing, the strongest fixed time selected on development races, a foot-contact rule and learned times shuffled across starts. Shuffling keeps the timing distribution while removing its connection to the runner. Count falls before exposure and test a second frozen runner.

**Decision.** Does state-dependent timing outperform a clock? A successful rival demonstrates vulnerability. Improving robustness would require retraining athletes and evaluating fresh opponents. Keep self-play and alternating updates as separate research ideas.

[Scope and rival proposal](https://github.com/waseem-m/the-impossible-olympics/pull/2)

## 6. Additional Olympic sports

**Purpose.** Expand the competition with events that teach a distinct decision. Existing examples include swimming, where a front-point reward encouraged motion without much whole-body travel, and changing-physics races, where the timing of practice mattered less reliably than expected.

**Ideas awaiting selection.** A precision landing could test control of take-off speed. A relay could test handoff timing. These are examples only. The next sport is open.

**Record for each candidate.** Describe the athlete, observations, actions, physics, reward, legal result, simplest baseline, likely loophole, training cost and what the audience can see. Select an event once we can explain what it adds and how to test it fairly.

## 7. Optional research — Can an athlete become its own coach?

**Timing.** Save this for after the 31 December presentation. Consider a small pilot beforehand only if all presentation priorities are secure and time remains. Keep the existing Academy protocol and training runs unchanged.

**[Read the full research discussion](SELF_DISTILLATION.md)** for seven integration ideas, the combined coach experiment, examples, comparisons and limitations.

**Ideas to explore independently**

- **Memory Coach.** Add a self-distillation loss to PPO using an athlete’s earlier checkpoints. Compare it with ordinary PPO and refresher practice. Does the athlete retain old skills, and does preserving them help or hinder learning hurdles?
- **Feedback Coach.** Inspired by [Reinforcement Learning via Self-Distillation](https://arxiv.org/abs/2601.20802), test whether a training-only teacher can use collision, take-off and landing diagnostics to suggest better actions. The competing athlete sees only ordinary observations. Check that the teacher actually improves decisions before distilling them.
- **Counterfactual retries.** Restore a pre-failure state and sample alternative actions. Can learning from successful retries beat spending the same simulation budget on fresh attempts?
- **Targeted practice.** Test whether a failure points to an earlier action or a skill worth revisiting. Compare targeted lessons with random refreshers. A collision alone cannot identify which lesson caused it.

**Evaluation.** Compare methods separately before combining them. Match simulator decisions including retries, report extra training costs and use paired seeds. Measure skill retention, learning speed and legal finishes on unfamiliar courses. No method has been selected.

## Decision history

Keep milestone descriptions current. Append a dated entry when a priority, hypothesis, design or conclusion changes. Preserve the earlier idea and explain why it changed. Link the relevant PR or evidence when available. For new milestones record the goal, rationale, proposed comparison, success criteria and unresolved choices.

| Date | Milestone | Decision and rationale |
|---|---|---|
| 2026-12-15 | Hurdles | Add speed and head-to-head outcomes because clearance counts alone can reverse the apparent ranking. |
| 2026-12-15 | Academy | Add staged training after hurdles and before the rival study. Preserve the running-first idea and test whether it helps or interferes with later skills. |
| 2026-12-15 | Rival | Keep the timing rival as a proposal so strategic timing can be isolated before considering two learning agents. |
| 2026-12-15 | Sports | Retain expansion as a goal. No new sport selected. |
| 2026-12-15 | Self-distillation | Keep PPO distillation and related coaching ideas open as the final optional research item. No presentation dependency. |
| 2026-12-15 | Arena | Record environment-first matchmaking across disciplines and bodies. Defer implementation. |
| 2026-12-15 | Presentation | Preserve a working course submission while research continues. No requirement to finish the entire roadmap before the talk. |
| 2026-12-15 | Presentation priorities | Promote the Interactive Arena to a required live milestone so the class can choose competitors and see the outcome. Defer the Academy, rival study, new sports and broader Arena features until after the course. |
