# The Impossible Olympics — Roadmap

**15 December 2026 · The Olympians · University of Haifa**

How do the rewards, practice conditions and information we give an athlete change what it learns? Each event should let the audience predict an outcome and then see the evidence.

| Order | Milestone | Status | Main question |
|---|---|---|---|
| 1 | Competitive hurdles | Development study complete | Can a faster but less reliable jumper win more races? |
| 2 | The Olympic Academy | Next research milestone, due before 31 December | Can athletes learn a difficult event without forgetting earlier skills? |
| 3 | Live Interactive Arena | Priority build alongside Academy, before 31 December | How do trained policies respond when the audience builds a new race and changes it in progress? |
| 4 | Adversarial opponents | Before 31 December, next work session | Can a rival learn when a runner is vulnerable? |
| 5 | Scientific review and presentation | Rehearse by 30 December | Which claims can we defend and demonstrate in 15 minutes? |
| 6 | Additional Olympic sports | Post-course, events open | Which new decisions should athletes learn? |

**31 December 2026 presentation.** Complete the Academy, live Arena and timing rival before the talk. Keep separate branches. Complete Academy experiments without interruption and build the live Arena in parallel. Retain the rival pilot for a later session. Freeze candidates by 25 December and check the offline package by 28 December. Reserve 29–30 December for rehearsal and fixes. Priorities are distinct from speaking time. Pick one primary comparison, a short audience challenge and one contrasting or negative result. Keep the rest reproducible in the supplement. Select on evidence quality, legibility and relevance, without hiding unsuccessful prespecified tests.

## 1. Competitive hurdles

**Why this matters.** On 100 varied courses the same cat cleared all seven hurdles 67 times with accurate readings and 83 times with a constant 40 cm reading. Among 54 mutual successes, the accurate reading led at the last hurdle 51 times. A clearance leaderboard and a race can reward different behaviours. These are retrospective seventh-hurdle results, not 80 m finish times.

**Design.** Race over 80 m with seven solid hurdles. The fastest legal finisher wins. Retain disqualifications and races with no winner. Compare rewards for clearance, speed and winning against frozen opponents. Separate changing the reading of a trained policy from training a runner without height information. Vary spread at fixed mean height. Examine take-off, flight, horizontal speed, trailing clearance and landing before attributing a delay to jump height.

**Decision.** Compare legal finishes by time across all starts, paired wins and losses, and timing where both qualify. Show variation across training seeds. Keep cats and bipeds separate for scientific conclusions. Do findings transfer to new courses and opponents?

**Outcome.** On 700 matched courses the original Vault beat its conservative 40 cm reading outright 423 times but qualified only 486 times to the conservative runner’s 617. With neutralized height inputs at initialization, Win earned 6,336 shared or outright victories to Fast’s 6,337 across 22,400 pairings each. No clear advantage emerged. The distinction between a learned skill and learning it again motivates the Academy.

[80 m findings and films](extras/sprint80/README.md) · [Race design and retrospective analysis](https://github.com/waseem-m/the-impossible-olympics/pull/3) · [Existing jump rules](extras/METHODS.md)

## 2. The Olympic Academy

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

**Study in progress.** Use a single biped controller from scratch for all five schedules. Match the counts of each lesson across sequential, mixed and refresher schedules. Compare with a version that reallocates vertical-jump time to moving jumps. Run the drills first to check that the metrics can distinguish holding still, recovering after a push, travelling, leaving the floor and landing. Use a shorter three-bar exam as a bridge to the seven-bar event. Keep separate gates for ballistics, contact, stable landing and legal finish.

**What would change our minds?** Show the learning curve under a fixed total budget, then compare at an equal number of final-task decisions. Call out the difference between slow learning, failure to transfer and losing a skill already demonstrated. Re-test the same starts across checkpoints. Include an uncut exam and an earlier-self replay backed by logged poses. A hierarchy of separate controllers would be a different study.

**Fairness and records.** Match body, PPO architecture, final scoring, tuning opportunities and total simulator decisions, counting every pretraining stage and rehearsal. Record initial weights, optimizer resets, stage budgets and advancement rules. Compare independent paired seeds on fresh common starts. At equal decision counts, evaluate every skill without updating weights. Plot checkpoints against skills to show acquisition, retention and forgetting. Report learning speed, final qualification, finish times, transfer and compute cost. Keep failures and distinguish a promising checkpoint from a repeatable training procedure.

## 3. Interactive Arena

**User goal.** Choose an environment, then race any compatible trained agents side by side. Try a sprint specialist against a hurdle specialist on a flat track, or a cat against a biped. Preserve historical checkpoints so an athlete can race its earlier self.

**Classroom version for 31 December.** Run inference on frozen checkpoints and integrate each lane with MuJoCo while the audience watches. Let the class combine compatible entrants and training ages, randomize a new reset, vary the course and physics, then intervene during the race. Record exactly when each change reached the simulator. Rematch the same entrants and reset with one change. Keep the [prerecorded Arena](https://github.com/waseem-m/the-impossible-olympics/pull/6) available offline as a separate fallback.

**Architecture.** Use the existing local SDL2 projection, illustrated stadium, CPU PyTorch policies, MuJoCo bodies and scoring code. Give each lane its native control period and a shared simulation clock. Apply audience changes to every lane at the next common decision boundary. Disclose sensor differences and whether a change was announced. Keep development tickets, changes and replay receipts separate from research data. No network service is needed on stage.

**Rehearsal.** By 25 December, test both matchups end to end. By 28 December, run on the presentation laptop without internet and keep the prerecorded films within reach. Rehearse one short prediction, intervention and result during 29–30 December. Additional sports and tournaments can follow after the course.

**Fairness.** Give each athlete its own body and controller in independent lanes with the same course, world settings, start signal and simulated clock. Match physical conditions even when control frequencies differ. Explain incompatible selections and record sensor defaults. Save the configuration and policy versions for replay. Label cross-body contests as exhibitions unless the comparison supports a specific scientific claim.

**Acceptance.** Race on new resets. Verify policy calls and physical changes in the live loop, unchanged motion before a manual switch and a different trajectory afterwards. Repeat from reset using the logged interventions and compare policy, state and outcome digests. Check real-time pacing, controls, compatibility errors, scoring and audience readability. Preserve all existing Live programs and historical films.

## 4. Adversarial opponents

**Idea.** Freeze a biped and train a PPO rival to choose when to announce one weak-leg interval. The proposed 20-second event gives two seconds of warning, then seven seconds at 35% left drive. Only timing changes. The rival sees the clock, torso motion and foot contacts.

**Test.** Compare the usual schedule, random timing, the strongest fixed time selected on development races, a foot-contact rule and learned times shuffled across starts. Shuffling keeps the timing distribution while removing its connection to the runner. Count falls before exposure and test a second frozen runner.

**Delivery.** Complete the timing comparison, a reproducible pair of races and the strongest simple baseline before 31 December. The rival must keep the same impairment duration and strength. Use common start keys and record actual exposure, including falls before onset.

**Decision.** Does state-dependent timing outperform a clock? A successful rival demonstrates vulnerability. Improving robustness would require retraining athletes and evaluating fresh opponents. Keep self-play and alternating updates as separate research ideas.

[Scope and rival proposal](https://github.com/waseem-m/the-impossible-olympics/pull/2)

## 5. Scientific review and presentation

**Aim.** Give the audience a prediction to make, a race to watch and a result they can interpret. Candidate stories include swimming reward exploitation, hurdle speed versus safety and the switching-practice result that failed to replicate.

**Review.** Link each claim to its data, filters, scoring code and limitations. Separate demonstrations from evaluation, starts from training seeds, and exploratory findings from independent confirmation. Check course coverage against both Haifa semesters and ACML. Attribute linked readings. Justify external methods separately and compare them with course baselines. The brief encourages research-informed choices without blanket authorization.

**Delivery.** Select the strongest evidence for the 8–20 page report excluding references. Keep technical supplements separate. Verify contribution credits, reproducibility instructions and the 15-minute presentation. Rehearse an offline fallback for live demonstrations.

[Course mapping](finals/COURSE.md) · [Classroom materials](finals/SCREENING.md) · [Project brief](https://teddylazebnik.com/files/haifa_rl_course/final_project.pdf)

## 6. Additional Olympic sports

**Purpose.** Expand the competition with events that teach a distinct decision. Existing examples include swimming, where a front-point reward encouraged motion without much whole-body travel, and changing-physics races, where the timing of practice mattered less reliably than expected.

**Ideas awaiting selection.** A precision landing could test control of take-off speed. A relay could test handoff timing. These are examples only. The next sport is open.

**Record for each candidate.** Describe the athlete, observations, actions, physics, reward, legal result, simplest baseline, likely loophole, training cost and what the audience can see. Select an event once we can explain what it adds and how to test it fairly.

## Decision history

Keep milestone descriptions current. Append a dated entry when a priority, hypothesis, design or conclusion changes. Preserve the earlier idea and explain why it changed. Link the relevant PR or evidence when available. For new milestones record the goal, rationale, proposed comparison, success criteria and unresolved choices.

| Date | Milestone | Decision and rationale |
|---|---|---|
| 2026-12-15 | Hurdles | Add speed and head-to-head outcomes because clearance counts alone can reverse the apparent ranking. |
| 2026-12-15 | Academy | Add staged training after hurdles and before the rival study. Preserve the running-first idea and test whether it helps or interferes with later skills. |
| 2026-12-15 | Rival | Keep the timing rival as a proposal so strategic timing can be isolated before considering two learning agents. |
| 2026-12-15 | Sports | Retain expansion as a goal. No new sport selected. |
| 2026-12-15 | Arena | Record environment-first matchmaking across disciplines and bodies. Defer implementation. |
| 2026-12-15 | Presentation | Preserve a working course submission while research continues. No requirement to finish the entire roadmap before the talk. |
| 2026-12-15 | Presentation priorities | Promote the Interactive Arena to a required live milestone so the class can choose competitors and see the outcome. Defer the Academy, rival study, new sports and broader Arena features until after the course. |
| 2026-12-15 | Hurdles review | Close the 80 m development comparison. Keep the original championship intact and use the speed–reliability contrast as a candidate story. |
| 2026-12-15 | Revised priorities | Move the Academy and the frozen-runner timing rival into the pre-31 December milestones alongside the Arena. Study all five coaching strategies. Complete the research before selecting the most informative demonstrations for the 15-minute talk. |
| 2026-12-15 | Live Arena clarification | Keep the Academy study running. Prioritize real-time inference and configurable audience interventions before 31 December. Preserve the offline recording as a fallback. Defer further rival work to the following session. |
