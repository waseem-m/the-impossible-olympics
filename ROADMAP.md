# The Impossible Olympics — Roadmap

**December 2026 · The Olympians · University of Haifa**

**Robust reinforcement learning.** Running asks how an athlete handles a physical law changing during a race. Hurdles asks how it handles unfamiliar heights and distances between obstacles. Both are central. Adversarial opponents and self-distillation are ways of investigating these questions. We evaluate improvement, recovery and retention separately.

**23 December release.** [Study guide](docs/tier1/STUDY.html) · [Rehearse the ten-minute demonstration](docs/tier1/REHEARSE.html) · [Evidence and limitations](docs/rl-study/README.md). The [new experimental rules](extras/tier1/PROTOCOL.md) and [hurdle controls](extras/tier1/HURDLES.md) preserve the original research. Running and hurdles use separate examiners. Hurdles keep ordinary physical laws.

| Order | Milestone | Status | Main question |
|---|---|---|---|
| 1 | Competitive hurdles | Development study complete | Can a faster but less reliable jumper win more races? |
| 2 | The Olympic Academy | [Development study complete](extras/output/pdf/Academy_Study.pdf) · 16 paired seeds | Can athletes learn a difficult event without forgetting earlier skills? |
| 3 | Live Interactive Arena | [Live on main](https://github.com/waseem-m/the-impossible-olympics/pull/8) · classroom rehearsal | How do trained policies respond when the audience builds a new race and changes it in progress? |
| 4 | [Memory Coach](extras/memory/RESULTS.md) | Complete · 16 new paired seeds, four extended | Can a saved balance policy protect an old skill without sacrificing the race? |
| 5 | [Adversarial opponents](https://github.com/waseem-m/the-impossible-olympics/pull/10) | Complete · [defence inconclusive](https://github.com/waseem-m/the-impossible-olympics/pull/13) | Can a rival learn when a runner is vulnerable? |
| 6 | [Learning from Alternative Decisions](https://github.com/waseem-m/the-impossible-olympics/pull/15) | Both studies complete | Can feedback about all the other timings improve a rival at first sight? |
| 7 | Scientific review and presentation | Rehearse by 30 December | Which claims can we defend and demonstrate in 10 minutes? |
| 8 | Additional Olympic sports | Post-course, events open | Which new decisions should athletes learn? |

**31 December 2026, 09:45–09:55.** Waseem opens with Atlas, continuous motor control and a Cat race under two surprising laws. Doaa contrasts changing the height with changing the spacing, tests a learned opponent and compares a former self with copying and rollback. Use the [local player](docs/tier1/OPEN.html) with recorded backups. The [live program](extras/tier1/COURSE.md) is available for questions. Test the projector, sound and a second local copy by 28 December. Rehearse both speakers together on 29–30 December.

### Earlier presentation decisions

The dates and cuts below record earlier proposals. The current ten-minute slot and two-sport focus supersede those presentation timings. The research record stays intact.

**Fifteen-minute cut.** Use [the classroom player](https://github.com/waseem-m/the-impossible-olympics/pull/11) and [speaker notes](https://github.com/waseem-m/the-impossible-olympics/blob/classroom-theatre/extras/theatre/TALK.md). Have the room predict whether an imaginary hurdle can help a runner. Explain Gaussian PPO, memory and the controlled budgets. Show the recovery and let a volunteer choose a fault time. Close with the rival’s counterfactual lesson and the first-start reversal. Leave other events for discussion.

### 22 December scope decision

Use three short demonstrations to tell one story about what the policy learned. Reserve the introduction for the problem, Gaussian PPO, the matched budget and the difference between a new training seed and another start.

1. **What did the athlete keep?** Show the [registered comparisons and four-seed budget check](extras/memory/RESULTS.md). Report acquisition separately from retention. Use the [4101 observation experiment](https://github.com/waseem-m/the-impossible-olympics/tree/stride-cues/extras/cues) as a test of behaviour on identical ground. Show the full cohort beside the selected runner.
2. **Can a student teach itself?** Lead with [Spring’s rematch](https://github.com/waseem-m/the-impossible-olympics/blob/athlete-teacher/extras/teacher/REMATCH_RESULT.md) against equal extra PPO. Distinguish recovering an earlier level from setting a record. Keep the transfer, two-skill and race-speed controls available for questions. One specialist teaching other runners is a different experiment.
3. **Can a rival learn from a decision it never took?** Pair the timing game with [the alternative choices study](https://github.com/waseem-m/the-impossible-olympics/blob/alternative-decisions/extras/choices/RESULTS.md). Include the sign change under sampling. Explain what changed on the second opponent and the inconclusive runner response.

**Stop rule for this cut.** Keep running jobs and locked evaluations intact. End work on fixed last-bar switches and joint offsets after their failed screens. Defer new teacher variants, new sports, open-ended opponent training and separate films for minor comparisons. Spend the remaining production effort on one clear visual per question, working offline playback and the live audience choice. Previous pilot rules and unfavorable outcomes remain visible. A promising exploratory result can motivate the next study without starting it before the talk.

## 1. Competitive hurdles

**Why this matters.** On 100 varied courses the same cat cleared all seven hurdles 67 times with accurate readings and 83 times with a constant 40 cm reading. Among 54 mutual successes, the accurate reading led at the last hurdle 51 times. A clearance leaderboard and a race can reward different behaviours. These are retrospective seventh-hurdle results, not 80 m finish times.

**Design.** Race over 80 m with seven solid hurdles. The fastest legal finisher wins. Retain disqualifications and races with no winner. Compare rewards for clearance, speed and winning against frozen opponents. Separate changing the reading of a trained policy from training a runner without height information. Vary spread at fixed mean height. Examine take-off, flight, horizontal speed, trailing clearance and landing before attributing a delay to jump height.

**Decision.** Compare legal finishes by time across all starts, paired wins and losses, and timing where both qualify. Show variation across training seeds. Keep cats and bipeds separate for scientific conclusions. Do findings transfer to new courses and opponents?

**Outcome.** On 700 matched courses the original Vault beat its conservative 40 cm reading outright 423 times but qualified only 486 times to the conservative runner’s 617. With neutralized height inputs at initialization, Win earned 6,336 shared or outright victories to Fast’s 6,337 across 22,400 pairings each. No clear advantage emerged. The distinction between a learned skill and learning it again motivates the Academy.

[80 m findings and films](extras/sprint80/README.md) · [Race design and retrospective analysis](https://github.com/waseem-m/the-impossible-olympics/pull/3) · [Existing jump rules](extras/METHODS.md)

## 2. The Olympic Academy

**Original idea.** Teach an athlete to run, recover balance after a drop, jump vertically, then run hurdles. Does breaking a difficult event into skills help the athlete learn faster or perform better with the same amount of practice?

Earlier champions inherited several checkpoints. That history motivates the question. It cannot establish whether staged training beats learning the final event directly. A vertical jumper could learn to stop before take-off. A specialist might forget how to sprint. Both are useful outcomes to investigate.

### What the students practised

One Gaussian PPO controller learns six continuous joint commands. The body and network stay the same throughout a student's career. We combined walking and sprinting into one flat-running lesson. Recovery uses an unannounced 80 ms torso push. Training and scoring use separate rules.

| Lesson | Independent test |
|---|---|
| Balance | Settle at the starting mark at the end of three seconds. A runner can stay upright and still fail. |
| Recovery | Regain the same posture after a push from either direction. |
| Running | Reach 16 m upright in eight seconds. Check alternating support separately. |
| Vertical jump | Leave the floor in the requested window and land near the start. |
| Moving jump | Jump at visible markers before solid barriers are introduced. |
| Low hurdles | Clear three collidable bars at one third height. |
| Final | Finish 24 m by 12 s, with three legal jumps across 12, 22 and 32 cm bars in a randomized order. |

### What changes between coaches?

| Coach | Practice schedule | Question |
|---|---|---|
| Direct | Train on the full event from the beginning. | Can preparation earn back the practice it costs? |
| Progressive | Raise physical bars in three stages. | Is changing difficulty sufficient? |
| Academy | Follow the lesson sequence above. | Does a staged course help? |
| Mixed | Shuffle the same amount of each lesson, with four final race units. | Does order matter? |
| Refreshers | Return to earlier lessons during race training. | Does revisiting skills improve retention? |
| No vertical | Reallocate vertical practice to moving jumps. | Does a stationary jump help a running jump? |
| Running first | Move flat running before balance and recovery. | Does changing the first skill alter transfer? |

**Fair comparison.** Seven schedules share 16 paired training seeds, 12,582,912 decisions each and 96 common graduation starts. The first five form four planned comparisons against Direct. The last two test specific changes. The [protocol](extras/academy/PROTOCOL.md) separates whole-budget performance, equal target exposure, acquired skill loss and new learning with only the actor mean transferred. [Two additional checks](extras/academy/ADDITIONAL_CHECKS.md) cover a common alternative learning rate and matched stay and go commands. Failures and interrupted work remain in the research record.

**Outcome.** Direct practice gave 100 legal finishes in 1,536 starts. Sequential Academy training gave eight. Across 16 independent training seeds the paired deficit was 5.99 percentage points, with a simultaneous interval of 0.90 to 11.08 points. None of the four alternatives showed a clear improvement. Even the leading arm passed only 6.51% of starts. One sub-millimetre [interpolation sensitivity](extras/academy/VALIDATION.md#one-borderline-finish) affected only a secondary arm.

**What to present.** All 16 Academy students acquired balance. Thirteen later showed severe behavioural loss. The [restart experiments](extras/academy/README.md#forgetting-retention-and-negative-transfer) put this in context. A graduate who had practised standing relearned it faster than a race specialist on average, yet a fresh actor learnt fastest. Easier hurdles gave a small early advantage when transferring into full race training. That comparison excludes the cost of preparation.

**In the classroom.** [Vote on the coaches](extras/academy/classroom/index.html), [inspect skill histories](extras/academy/classroom/Report_Card.html) or [judge a landing](extras/academy/classroom/Jury.html). The 441 [recorded lesson trials](extras/academy/classroom/Academy.html) use one common start. Run `extras/academy/play` for the live 24 m task with a new reset. Press C for the [exploratory clock comparison](extras/academy/CLOCK_RESULTS.md). The audience never supplies data to the study.

## 3. Interactive Arena

**User goal.** Choose an environment, then race any compatible trained agents side by side. Try a sprint specialist against a hurdle specialist on a flat track, or a cat against a biped. Preserve historical checkpoints so an athlete can race its earlier self.

**Classroom version.** Run inference on frozen checkpoints and integrate each lane with MuJoCo while the audience watches. Let the class combine compatible entrants and training ages, randomize a new reset, vary the course and physics, then intervene during the race. Record exactly when each change reached the simulator. Rematch the same entrants and reset with one change. Keep the [prerecorded Arena](https://github.com/waseem-m/the-impossible-olympics/pull/6) available offline as a separate fallback.

**Architecture.** Use the existing local SDL2 projection, illustrated stadium, CPU PyTorch policies, MuJoCo bodies and scoring code. Give each lane its native control period and a shared simulation clock. Apply audience changes to every lane at the next common decision boundary. Disclose sensor differences and whether a change was announced. Keep development tickets, changes and replay receipts separate from research data. No network service is needed on stage.

**Rehearsal.** The [runtime](https://github.com/waseem-m/the-impossible-olympics/tree/main/extras/arena_runtime) supports 20, 40, 60, 80 and 100 s exhibitions. Launch `extras/arena_runtime/play`, then Q and 1 for the crowd experiment. Award no medal if everyone fails. The [deployment guide](extras/academy/DEPLOYMENT.md) covers 63 classroom checkpoints, 210 additional published policies, the local archive and the recorded fallback. Rehearse the actual projector, the speed controls and one replay, with the network off.

**Fairness.** Give each athlete its own body and controller in independent lanes with the same course, world settings, start signal and simulated clock. Match physical conditions even when control frequencies differ. Explain incompatible selections and record sensor defaults. Save the configuration and policy versions for replay. Label cross-body contests as exhibitions unless the comparison supports a specific scientific claim.

**Checks.** [Policy and physics tests](https://github.com/waseem-m/the-impossible-olympics/blob/main/extras/arena_runtime/CHECKS.md) cover streamed decisions, intervention boundaries, incompatible entrants and replay from receipts. A virtual desktop test exercised an actual gravity override and restoration as well as both clock lanes in the Academy. The [paired clock study](extras/academy/CLOCK_RESULTS.md) uses three bars and one physical deadline. It cannot explain every failure in a longer, seven-bar exhibition.

## 4. Memory Coach

**Why now?** Thirteen of sixteen Academy graduates met the predeclared severe balance loss threshold. A graduate can fail by running away from the mark, even if it stays upright. Can an early policy teach its later self when to stop?

**Comparison.** Start with a small pilot. Then compare ordinary Academy PPO, real refresher practice and previous-policy self-distillation under equal decision and update budgets. Test whether slowing policy change on the very same memories explains retention. Use fresh paired seed blocks, equal computational work per update, an explicit transfer test and all final races. Include failures. Describe any extra cost versus the unmodified algorithm.

**Decision.** Test retention and hurdle outcomes separately. A retained skill can coexist with worse new learning. Show a common start before and after training, the number of independently trained students and uncertainty across them. See the [study directory](extras/memory/) and [research background](SELF_DISTILLATION.md).

**Outcome.** See the [paired results, costs, controls and live exercise](extras/memory/RESULTS.md). Coach kept balance on 384/384 tests versus 90/384 for Plain. It finished 239/1,536 races versus 276 for Direct and 297 for Progressive. Neither paired race contrast established a direction. The four longer Coach runs finished 101/384 with extra racing and 10/384 with doubled lessons. Retention is the strong claim. The [standardized evaluation](https://github.com/waseem-m/the-impossible-olympics/pull/18) is a separate development study.

**What to compare.** The [five-arm retention study](extras/memory/PROTOCOL.md) has its own locked analysis. The [race extension](extras/memory/EXTENSION.md) adds Direct and Progressive PPO at 12,582,912 decisions each, paired starts and learning curves. [More practice](extras/memory/LONGER.md) compares longer preparation with extra race experience. Each is a distinct question and has its own success criteria.

**Longer careers.** The [prespecified resource check](extras/memory/evidence/allocation.json) counted 4,303 completed slots across the three concurrent schedules in two hours. At 0.598 slots/s this was below 1.05, so the longer test covers four paired seeds and all six schedules. That gives 24 athletes, each with 25,165,824 decisions. We made this choice before grading. The two 128-unit studies retain all 16 seeds.

### In parallel with retention · Hurdle acquisition

Of the Academy's 690 first clearances, 71 extended to a second. [Replay the failures](extras/memory/BOTTLENECK.md) from identical starts with a physical obstacle, a visible collision-free obstacle and empty ground. Cross actual and indicated heights. Use the failures to motivate small training pilots. Expand promising interventions against unchanged, budget-matched controls and measure legal 24 m finishes on fresh development starts. Keep the original physics and referee. An athlete can remember how to stand without having learned to jump repeatedly.

**First tests.** [Extending practice](https://github.com/waseem-m/the-impossible-olympics/blob/2a7b81d1e3768faa0b8215f725b155a1a52fd6fa/extras/clinic/DURATION.md) threefold after graduation yielded at most 1/48 legal finishes per strategy on two parents. [Asking another athlete](https://github.com/waseem-m/the-impossible-olympics/blob/2a7b81d1e3768faa0b8215f725b155a1a52fd6fa/extras/clinic/APPRENTICE.md) for actions on the student's own states gave 41/48 with original inputs, versus 28/48 with demonstrations. This is assisted acquisition. [Twelve further students](https://github.com/waseem-m/the-impossible-olympics/blob/2a7b81d1e3768faa0b8215f725b155a1a52fd6fa/extras/clinic/TRANSFER.md) test repeatability, with teacher costs separate.

### What can athletes teach themselves?

[Review the evidence](https://github.com/waseem-m/the-impossible-olympics/blob/7ed5ee0fa57ff4ef0e5171b02c134ef35ddae7ae/extras/teacher/LITERATURE.md) across 65 primary sources. The [experimental roadmap](https://github.com/waseem-m/the-impossible-olympics/blob/7ed5ee0fa57ff4ef0e5171b02c134ef35ddae7ae/extras/teacher/ROADMAP.md) distinguishes four goals. Retain an acquired skill. Acquire a missing one. Improve past a previous best. Combine skills into a single actor. For each goal compare with a cheaper way to use the same information.

* [Archive and self-imitation](https://github.com/waseem-m/the-impossible-olympics/blob/7ed5ee0fa57ff4ef0e5171b02c134ef35ddae7ae/extras/teacher/HIGHLIGHTS.md) ask whether legal segments can teach a complete jump sequence. Keep free rollback as a control.
* [Conditional output](https://github.com/waseem-m/the-impossible-olympics/blob/7ed5ee0fa57ff4ef0e5171b02c134ef35ddae7ae/extras/teacher/STILL.md) asks whether command cues can separate incompatible movements at low memory cost. [Joint competence](https://github.com/waseem-m/the-impossible-olympics/blob/7ed5ee0fa57ff4ef0e5171b02c134ef35ddae7ae/extras/teacher/DUAL.md) tests balance and hurdles from reset.
* [Two ages of Spring](https://github.com/waseem-m/the-impossible-olympics/blob/7ed5ee0fa57ff4ef0e5171b02c134ef35ddae7ae/extras/teacher/SPRINT.md) test recovery and improvement with PPO, policy copying, a KL anchor and Proximal Policy Distillation. [Learning from alternative paths](https://github.com/waseem-m/the-impossible-olympics/blob/7ed5ee0fa57ff4ef0e5171b02c134ef35ddae7ae/extras/teacher/CLOSING.md) tests whether a student can beat an earlier champion and a simple two-policy handoff.

[Watch The Time Machine](https://github.com/waseem-m/the-impossible-olympics/blob/c312835f6234fdcee39aedd512b381a5bae6969b/extras/teacher/FILM.md). A student with one extra output beat its earlier self 43–0 on 48 screening races, then lost 10–29 against using both networks. [The follow-up](https://github.com/waseem-m/the-impossible-olympics/blob/c312835f6234fdcee39aedd512b381a5bae6969b/extras/teacher/OVERTIME.md) tests both comparisons over new practice sets. The hero of the film is one historical athlete.

**22 December findings.** [The eight-set finishing experiment](https://github.com/waseem-m/the-impossible-olympics/blob/d4e1e90bc5619b731ce9faa09b276b66af3cd3d7/extras/teacher/STRIDE_RESULT.md) turned a learned adjustment into a faster finish. Doubling the change to a 390-parameter output beat the unmodified two-policy handoff 639 times, lost 22, tied three times and shared 104 failures. The median gain on mutual finishes was 26 ms. [The new control](https://github.com/waseem-m/the-impossible-olympics/blob/d4e1e90bc5619b731ce9faa09b276b66af3cd3d7/extras/teacher/OPENING.md) tests doubling a change without learning it. These are comparisons within one specialist’s history.

[Three ages of Spring](https://github.com/waseem-m/the-impossible-olympics/blob/7367199090b043fc4f2171b34364c826411004d4/extras/clinic/BUDGET_RESULT.md) show why the old 46/48 demonstration alone could mislead. On 144 starts the cost-matched, classroom and last versions completed 11, 137 and 75 races. [Switching to past policies](https://github.com/waseem-m/the-impossible-olympics/blob/d4e1e90bc5619b731ce9faa09b276b66af3cd3d7/extras/teacher/PAST_RESULT.md) failed the practice gate. Even [rewinding to try 25 motor decisions](https://github.com/waseem-m/the-impossible-olympics/blob/d4e1e90bc5619b731ce9faa09b276b66af3cd3d7/extras/teacher/SECOND_RESULT.md) could only rescue two of the 24 practice attempts, both on the same low finish. Keep expert-assisted acquisition separate from teaching oneself.

**Final specialist controls.** [Eight practice seeds](https://github.com/waseem-m/the-impossible-olympics/pull/12) improved from 484/768 legal finishes under extra PPO to 659 with copying and 661 with proximal distillation, all within Spring’s career. Simple extrapolation beat the trained closing move in paired wins. End this series. Under [external assistance](https://github.com/waseem-m/the-impossible-olympics/pull/14) all twelve struggling graduates improved, from 4/576 to 427/576 overall. Fresh learners achieved 453/576 with the same expert advice. Do not infer an advantage for expensive preparation in that setting.

## 5. Adversarial opponents

**Idea.** Freeze a biped and train a PPO rival to choose when to announce one weak-leg interval. The 20-second event gives two seconds of warning, then seven seconds at 35% left drive. Only timing changes. The rival sees the clock, torso motion and foot contacts.

**Test.** Compare the usual schedule, random timing, the strongest fixed time selected on development races, a foot-contact rule and learned times shuffled across starts. Shuffling keeps the timing distribution while removing its connection to the runner. Count falls before exposure and test a second frozen runner.

**Result.** The [frozen challenge](https://github.com/waseem-m/the-impossible-olympics/blob/4d40da1552f8ee99976be9ea8ee2032a421149f2/extras/rival/README.md) used 512 development starts and 12 trained rivals. Relay lost 7.79 m compared with the best practice clock and 9.61 m compared with the same warnings reassigned across starts. Both prespecified intervals were positive. The same rivals allowed Switch to travel 16.02 m farther than its tuned clock. All 384 independent uninterrupted trials reproduced the decisions, trajectories, distances and two-second recovery. [Play against the rival](https://github.com/waseem-m/the-impossible-olympics/blob/4d40da1552f8ee99976be9ea8ee2032a421149f2/extras/rival/LIVE.md) or [watch the selected cases](https://github.com/waseem-m/the-impossible-olympics/blob/4d40da1552f8ee99976be9ea8ee2032a421149f2/extras/rival/films/The_Timing_Trap.mp4).

**Defence.** The [pilot](https://github.com/waseem-m/the-impossible-olympics/blob/ffd1fc50aad6aa5c1af7ddc66fa25902d9c6c0d8/extras/response/PILOT.md) justified a [separate comparison](https://github.com/waseem-m/the-impossible-olympics/blob/ffd1fc50aad6aa5c1af7ddc66fa25902d9c6c0d8/extras/response/DEFENCE.md) with 96 frozen response policies. Can Relay use its own experience to choose when to start responding to a public warning? Keep the same physics, rivals and motor network. Compare practice with the actual opponent and the same times shuffled across starts. Keep self-play and alternating updates as separate research ideas.

[Scope and rival proposal](https://github.com/waseem-m/the-impossible-olympics/pull/2) · [Frozen comparison](https://github.com/waseem-m/the-impossible-olympics/blob/6f1ac930f2158639f1b2705e87b4c25b598dac3f/extras/rival/PROTOCOL.md) · [Play the timing challenge](https://github.com/waseem-m/the-impossible-olympics/blob/6f1ac930f2158639f1b2705e87b4c25b598dac3f/extras/rival/SHOW.md)

## 6. Learning from Alternative Decisions

**Idea.** A timing rival experiences one consequence. The simulator can also report what each of the other legal times would have done on that same start. Convert those **training-only** outcomes into advice about waiting or acting now. An independent student then competes without access to the table. This is [SDPO-inspired hindsight supervision](SELF_DISTILLATION.md#idea-2--learning-from-the-opponents-alternative-decisions), an external extension.

**Test.** Freeze ordinary PPO and the simple controls first. Compare hard and soft advice, a time-only student, and joint learning. Keep the same ordinary sensors. Account for every alternative simulation and training update. Test the proposed teacher, the student's first-attempt performance, state matching, transfer and remaining gap to hindsight. Use fresh development comparisons after the previous study. A privileged teacher may exploit details a student cannot observe.

**Decision.** Show both distance and preference for particular timings. Require a gain over a clock and reassigned timings before crediting physical cues. Preserve failed variants and keep the simulator table separate from the original championship.

**Registered experiment.** [The feedback comparison](https://github.com/waseem-m/the-impossible-olympics/blob/52ce66362c3c951fe74d9b9aac0b938ce90c55ce/extras/choices/PROTOCOL.md) pairs twelve rivals across the original policy, additional PPO, direct optimization of the same alternatives and several kinds of feedback. The 192 evaluation policies and calibration choices were frozen before generating the independent test races. Keep this comparison separate from any future training of the runner against an adversary.

**Two opponents.** The first rival failed on Switch. After deliberately giving a student access to Switch practice, can it learn this new opponent without forgetting Relay? The [pilot](https://github.com/waseem-m/the-impossible-olympics/blob/bf7c6b6d0caa2b23a8d25c40aee5327d42fce008/extras/choices/SECOND.md) justified a [fresh test](https://github.com/waseem-m/the-impossible-olympics/blob/bf7c6b6d0caa2b23a8d25c40aee5327d42fce008/extras/choices/BOTH.md) of new-only practice, prior-policy distillation and mixed practice. Only the original study tests transfer to Switch before the student sees that opponent.

**Decision after the exam.** [The registered result](https://github.com/waseem-m/the-impossible-olympics/blob/99ebd2b4b6393c9213b2bdd5d8b73d9782f87204/extras/choices/README.md) cleared all three thresholds. The rival taught on Switch while preserving its own past Relay probabilities cut 14.36 m from Switch against a loss of 0.10 m on Relay. It gained 4.61 m over Switch-only practice averaged across runners. Mixed practice was competitive. This is consolidation on known opponents. Stop before open-ended self-play. The [runner's response](https://github.com/waseem-m/the-impossible-olympics/pull/13) gained 1.34 m over a fixed delay with an interval spanning zero. Keep the latter comparison in the supplement.

## 7. Scientific review and presentation

**Aim.** Give the audience a prediction to make, a race to watch and a result they can interpret. Candidate stories include swimming reward exploitation, hurdle speed versus safety and the switching-practice result that failed to replicate.

**Review.** Link each claim to its data, filters, scoring code and limitations. Separate demonstrations from evaluation, starts from training seeds, and exploratory findings from independent confirmation. Check course coverage against both Haifa semesters and ACML. Attribute linked readings. Justify external methods separately and compare them with course baselines. The brief encourages research-informed choices without blanket authorization.

**Delivery.** Select the strongest evidence for the 8–20 page report excluding references. Keep technical supplements separate. Verify contribution credits, reproducibility instructions and the 10-minute presentation. Rehearse an offline fallback for live demonstrations.

[Course mapping](finals/COURSE.md) · [Classroom materials](finals/SCREENING.md) · [Project brief](https://teddylazebnik.com/files/haifa_rl_course/final_project.pdf)

## 8. Additional Olympic sports

**Purpose.** Expand the competition with events that teach a distinct decision. Existing examples include swimming, where a front-point reward encouraged motion without much whole-body travel, and changing-physics races, where the timing of practice mattered less reliably than expected.

**Ideas awaiting selection.** A precision landing could test control of take-off speed. A relay could test handoff timing. These are examples only. The next sport is open.

**Record for each candidate.** Describe the athlete, observations, actions, physics, reward, legal result, simplest baseline, likely loophole, training cost and what the audience can see. Select an event once we can explain what it adds and how to test it fairly.

## Other research options

The [original discussion](SELF_DISTILLATION.md) also considers a feedback coach, repeated attempts, delayed or missing sensors, a multi-sport policy and targeted practice. These remain possible future investigations. The pre-presentation investigations above stand on their own.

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
| 2026-12-15 | Hurdles review | Close the 80 m development comparison. Keep the original championship intact and use the speed–reliability contrast as a candidate story. |
| 2026-12-15 | Revised priorities | Move the Academy and the frozen-runner timing rival into the pre-31 December milestones alongside the Arena. Study all five coaching strategies. Complete the research before selecting the most informative demonstrations for the 15-minute talk. |
| 2026-12-15 | Live Arena clarification | Keep the Academy study running. Prioritize real-time inference and configurable audience interventions before 31 December. Preserve the offline recording as a fallback. Defer further rival work to the following session. |
| 2026-12-21 | Live rehearsal | Verify audience controls and replay from reset. Add a live version of the original Academy exam and isolate the time cue in a separate development study. Leave the longer Arena and prerecorded fallback intact. |
| 2026-12-22 | Academy results | Retain the negative curriculum result, the balance loss and the controlled restarts. Prepare both offline screenings and live classroom modes. Keep the rival investigation separate for the next work session. |
| 2026-12-22 | New research order | Promote Memory Coach after 13 severe balance losses in 16 Academy students. Follow with the frozen-runner timing rival, then Learning from Alternative Decisions. Separate the course PPO study from both research extensions. Keep the earlier Academy, all championship evidence and both Arena players intact. |
| 2026-12-22 | Hurdle acquisition | Extend the failure audit to actual improvement trials. Preserve the original Academy as a baseline. Study acquisition separately from retention and keep both timing milestones. |
| 2026-12-22 | Matched comparisons | Add Direct, Progressive and a separate doubled-duration study. Preserve the original five-arm study and its interpretation. |
| 2026-12-22 | The athlete as its own teacher | Extend the review to robotics, locomotion and games. Prioritize acquisition and improvement in small experiments alongside the locked memory, timing and alternative-outcome comparisons. Keep previous work, branch boundaries and classroom deadlines. |
