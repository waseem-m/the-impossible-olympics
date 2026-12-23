[Report home](README.md) · [Methods](methods.md) · [Athletes](athletes.md) · [Study index](index.md) · [Roadmap](roadmap.md)

# 5 · One question at a time

For a first reading compare two controlled changes. In [running](running-test.md) change the timing of physics exposure while keeping counts under every law equal. In [hurdles](hurdle-test.md) change the height or position of the obstacles for an already trained policy. The former changes training, the latter changes the exam. Neither isolates the effect of another athlete's architecture.

The [index](index.md) holds designs, exact trials and source links. The [score tables](results.md) give denominators, training costs and uncertainty. Here we focus on why each comparison exists and which alternative explanation survived it.

## Does practising surprises create a more adaptable runner?

We first needed locomotion and reproducible switches. All four early PPO development pilots learned to move forward. Early checks covered 480 continuation cases. The later controlled study expanded the sample and the checks. Treat the pilots as feasibility evidence.

A switching runner might recover faster simply because it approaches the change in a more stable pose. Six parallel lanes let Atlas see three Earth examples and one of each altered world at each step. Jolt received the same aggregate exposure but experienced transitions. Blitz received only Earth. Per original trio, use 16 fresh starts and score deterministic distance. Jolt beat Atlas on surprise distance in three of eight pairs.

To isolate **sensitivity to change**, compare the Jolt-minus-Atlas gap on changing races with the same gap on fixed races. Include reversed disturbances to balance exposure. The gap shifted from −2.83 m to −1.87 m. This relative gain of 0.96 m favoured Jolt in only four pairs. For each incoming state at a switch, continue with both actors with and without the disturbance. The mean contributions were +1.26 m from the controller and −0.30 m from incoming states. A smaller disadvantage still leaves a slower athlete.

The promising Sleepy Leg contrast (+2.45 m, eight positive pairs) triggered a new test. With 16 fresh policy pairs and 32 new starts, six pairs improved, mean −0.29 m. Temporary weakness and temporary restoration contributed −3.91 and +3.33 m in their respective directions. Crossing old policies with new starts gave +2.37 m. New policies on old starts gave +0.05 m. The change tracked the learned policies more closely than the reset bank. This diagnosis reuses both cohorts.

**Robustness checks.** Physical gauges, reversed orders, perturbation size, recovery windows and longer clocks probe different kinds of transfer. The longer cat programme raised five-event mean distance from 84.78 to 97.69 m for Blitz, 52.41 to 65.32 for Atlas and 65.81 to 97.31 for Jolt over three trios and 20 starts per event. It changed both training duration and rate. Rescaling a 20 s clock for a 100 s demonstration does not create a separately trained endurance runner.

## Why PPO, and what does a runner exploit?

We paired five training seeds at 786,432 decisions per fit and ten evaluation keys for the separate Jolt comparison. PPO won all 15 comparisons. More frequent TD updates and a widened Monte Carlo rate search tested unequal optimization opportunities. On five fresh trios, the wider search yielded 3.18 m for MC, 9.17 for its baseline variant, 38.62 for PPO. The component tests help explain why.

| Change from the PPO recipe | Effect on mean distance | What changed |
|---|---:|---|
| One pass | −16.67 m | Less reuse of sampled decisions |
| One-step error | −34.32 m | Greater reliance on the immediate critic |
| Full return | −20.46 m | Longer, noisier credit assignment |
| Wider clip | −2.12 m | Two seeds improved |

Initial action spreads 0.223, 0.607 and 1.0 yielded 30.15, 40.68 and 32.04 m. Sampling the middle policy at test gave 35.48 m. Training exploration and execution noise answer separate questions.

Distance alone allowed a striking Atlas example with 10.11 s inverted. Withholding upside-down credit gave +1.27 credited metres in eight fresh triplets, ranging from −22.08 to +16.59. Removing one seed could flip the sign. In the biped, perfect-looking survival concealed hopping. Shared leg control gave 99/100 finishes and zero strict gait passes. Freezing one leg and fitting the other also failed. The grip, input scale, control sharing and training-rate investigations led to a whole-body policy selected for supported alternation.

The strict goal combined 20 s upright, 50 m travel, 20 loaded lead changes and four in the last five seconds. The selected walker passed 95/100 and 493/500 more. An unselected 96/100 did not replace it. Eight fresh parents forked into two learning-rate schedules and neither schedule reproduced the target. Repeating deployment is easier than repeating discovery.

## What makes swimming a real transport task?

An articulated swimmer can rotate a tracked point forward without moving the whole body as far. Comparing the root reward with centre-of-mass reward while measuring both by body displacement produced a mean gain of **6.313 m** (SD 0.025, five paired fits). Penalizing drift then asked a different question about staying in a lane. Surge's strong selected result also has a larger budget. The causal evidence concerns the controlled reward change. [Specialist evidence](../../extras/METHODS.md).

## Is the jumper using its eyes?

Hold the actor and starting state fixed. Remove the physical bar and show readings of 12, 26 and 40 cm. Ask whether the whole-body peak gap rises by at least 1 cm at both transitions and whether the same athlete clears all three real heights. Gauge met the joint criterion on 91/100 and Leap on 83/100. On a real 40 cm hurdle, telling Gauge 12 cm instead of 40 cut success from 95 to zero. Leap fell from 100 to 60. This demonstrates useful dependence on the signal, without proving optimal motion.

Repeated bars introduce a landing problem. Spacing, cue timing, repeated jumps, short sensor windows and contact checks probe when the information matters. Do not infer solver contact from a sampled picture. In the earlier varied seven-bar comparison, accurate Vault readings led to 67 full clearances and fixed 40 cm to 83. Among 54 common successes, accurate readings led 51 times at bar seven. This motivated a timed finish beyond the bars.

In the 80 m study the frozen parent qualified 486/700 versus 617/700 under the conservative input. The adaptive parent won 423 outright head-to-head. We paired three terminal objectives with truthful or constant-height training, preserving range inputs and neutralizing inherited height weights. At fixed budget the truthful Fast and Win students tied at 28.29% versus a single uniformly chosen rival. Win beat the whole field only 2.38% of the time. Different objectives and opponents define different winners. [Six cells](../../extras/sprint80/README.md).

## Can school teach a race?

One unit costs 98,304 decisions, or three slots of 32,768. The pilot after 48 slots per drill produced 48/48 stand, 31 recovery, 45 vertical, 22 run, five moving jumps and zero per obstacle course. A two-seed rate screen across seven schedules gave 19/336 finishes at 0.00022 versus 8 at 0.00034. Those seeds selected a common learning rate and stayed out of the 16-seed comparison.

| Timetable | First 64 units | Last 64 | Hypothesis |
|---|---|---|---|
| Direct | Full heights | Full heights | Practice the complete task to avoid transfer cost. |
| Progressive | 32 low, 32 medium | Full heights | Preserve the race structure while easing early exploration. |
| Academy | 4 stand, 8 recover, 16 run, 8 up, 16 markers, 12 low | Full heights | Compose easier building blocks. |

Other schedules in the [register](athletes.md) isolate lesson order and substitution. Keep the networks, starting weights, rewards per task and total budget fixed. Carry the critic, exploration and optimizer through lesson changes. The final checkpoint is mandatory. [Direct led](results.md#original-academy-at-graduation). Why?

* **Opportunity cost.** After 64 full race units Direct had 54/1,536 finishes. Academy had eight with equal race practice plus 64 preparatory units. Difference −2.99 percentage points [−5.37, −0.61]. Training age and rate remain different.
* **Reusable features.** Across the two tasks there were 112 restart branches. Race restarts used the 64-unit actors from Academy, Progressive and No vertical, plus fresh controls. Stand restarts used Academy and Direct graduates plus fresh controls. Copy only the action means, reset the critic and optimizer, set initial spread to 0.35 and keep the learning rate constant. Over another 1,572,864 decisions, Progressive improved average race success relative to fresh by 1.69 points [0.35, 3.04]. Academy gained 0.02. This short-window benefit excludes the cost of learning the starting point.
* **Competition between lessons.** After 28 common units, eight units of vertical instead of moving jumps raised vertical performance 21.6 points and reduced running by 25.8. Final legal counts were eight versus seven. One skill improved at another's expense without a convincing race dividend.
* **Forgetting.** Require at least 18/24 immediately after learning, then a loss of at least 12 to at most six. All 16 acquired balance. Thirteen later lost it, versus 12 with Refreshers. None met the acquisition threshold at the end of moving jumps or low hurdles. Failure to acquire requires a different remedy.
* **Recoverability.** Just before and after running, stay passes fell from 378/384 to 70/384. In 216 post-run trials the athlete stayed upright but departed. Short retraining yielded average standing success of 58.0% from Academy, 22.9% from Direct, 80.1% fresh. Some experience transferred between old policies yet both lagged fresh learning.

## Where does the hurdle sequence break?

| Legal prefix | Start | One | Two | Three | Finish |
|---|---:|---:|---:|---:|---:|
| Academy | 1,536 | 690 | 71 | 18 | 8 |
| Direct | 1,536 | 1,088 | 364 | 113 | 100 |

Just 10.3% of Academy first successes reached two, versus 33.5% for Direct. Of the 619 Academy streaks ending at one, 339 stopped short without hitting bar two, including 331 falls. Another 232 hit it. Of the 18 three-jump attempts, nine timed out and one fell. Time matters near the end but cannot explain the earlier losses.

The [paired intervention](https://github.com/waseem-m/the-impossible-olympics/blob/c2eb8025cce0fa7b0f276519dfaa183010637913/extras/memory/BOTTLENECK.md) varied only the middle bar in seven conditions over 21,504 trajectories. Among 596 Academy trials securely through one when the next cue appeared, 135 stayed upright to 15 m with a solid second bar, 227 with its image alone and 281 with neither. Removing the physical collision helped. Removing the reading helped further. Still, 315 failed on the empty segment. Physical height mattered, while matching rather than inverting the two height readings changed two-jump success by −0.10 points [−0.66, +0.47]. The 15 m diagnostic is distinct from completing a legal race.

After an initial screen in which the wider exploration variant produced one finish, another test allowed 3,145,728 additional actions per fit. More practice on two graduates bought only 1/48 legal finishes versus zero for shaped clearance and recovery, broader exploration or gentler restart. In another 1,048,576-decision continuation per fit, only the original-sensor plus line treatment earned even one finish. Sparse exposure to the late bars motivated external advice.

## Can a policy remember, or acquire something new?

The two-seed memory pilot needed the longer running screen to separate strengths. At slot 84, zero weight gave 2/48 stand passes. All three positive weights gave 48/48. Run totals were 23, 23, 21 and 41 for weights 0, 0.3, 3 and 30. The choice of 30 preceded the new cohort. All 16 fresh seed blocks have since finished. The [primary standing comparison](https://github.com/waseem-m/the-impossible-olympics/blob/3d662155909ea06754a31420622571ce1397fd9e/extras/memory/PROTOCOL.md) and [paired racing extension](https://github.com/waseem-m/the-impossible-olympics/blob/3d662155909ea06754a31420622571ce1397fd9e/extras/memory/EXTENSION.md) keep separate tests. See [full results](results.md#memory-coach-at-the-cutoff) and [learning curves](curves.md#fresh-students).

**The invisible hurdle.** Coach 4101 finished 74/96 but passed zero flat starts. On the same empty floor for eight seconds, merely showing virtual hurdles restored 16/24 full flat passes. A 12 s clock alone restored zero. On the first 24 race starts the projected and real lanes had identical actions and poses, 20 legal successes. The cue changes behaviour even without physical support. Another 54/96 runner, 4111, also failed flat running. One mechanism need not fit both. [Case](https://github.com/waseem-m/the-impossible-olympics/blob/f7c870ec91517fe87439d0573e7992e3d94ca66a/extras/cues/CASE.md).

An independent clock sensitivity check on the original 112 graduates held the physical deadline fixed. A slower displayed countdown lowered finishes from 89 to 52 across 2,688 paired starts. For 4101 the 24-key trajectory at units 28, 64, 96, 112 and 128 was 24, 24, 5, 0, 0 flat passes and 0, 3, 1, 14, 20 solid race passes. The [grouped probe](https://github.com/waseem-m/the-impossible-olympics/blob/f7c870ec91517fe87439d0573e7992e3d94ca66a/extras/cues/evidence/group/study-4101/counterfactuals.csv) and [second group](cue-panel.md) use six starts per athlete instead of 24. On that short panel 4111 went from zero to six flat passes with the 8 s clock and virtual bars. [Direct and Progressive probes](https://github.com/waseem-m/the-impossible-olympics/blob/f7c870ec91517fe87439d0573e7992e3d94ca66a/extras/cues/evidence/group/field-4101/counterfactuals.csv) show variation in both directions. Keep these interventions separate from official race grades.

**What changed when we checked everyone?** All 24 attempts by 4101 reached 16 m with cues at the eight-second setting. Only 16 met the full flat criterion. The 20 legal obstacle passes above come from a third test. Across 112 graduates, switching on cues during an eight-second empty-track trial improved reaching 16 m for 24 policies, hurt 45 and tied for 43. The average fell 5.65 percentage points. Just four graduates, including a Direct student, met the wider profile of ≥48/96 race, ≥12/24 marker and ≤6/24 flat passes. The selected example is striking and atypical. [All 2,688 branches](https://github.com/waseem-m/the-impossible-olympics/blob/3d9edc3fd161a6a56578b42a4b1fbceb459de5c3/extras/cues/COHORT.md).

![Across all seven strategies the same cue sometimes helped and sometimes hurt](figures/cohort.png)

**Self-imitation.** Four careers supplied archives. Two supplied zero complete legal races in the selection bank. At 1,024 fitting updates the best-age student had 13/128 successes, rollback 12, final 5, selected clips 4 and multi-skill School 1. One Refreshers career supplied all 13. Re-examining the four on 64 new starts each, conditional student questions preserved the rollback's 26/256 races and restored 96/96 stand passes. A shared network with questions retained just 5/256 races. This is useful separation of outputs, with little evidence of creating a stronger racer from rare clips.

**External acquisition and combined skills.** The [clinic](results.md#assisted-acquisition) showed that Spring's labels rescue weak students. On a different 576-pair exam the assisted students originally stood 1 time and raced 424 times successfully. Training a stationary head on their own earlier balance and recovery policies’ answers gave 576 stands and preserved 424 races. Replacing the output on every task gave 6 races, changing the whole network 127. Direct routing to a stored network restored 572 stands and 282 recoveries versus 233 recoveries with conditional questions. The command at reset selects a task. This test cannot demonstrate switching mid-stride.

## Can we improve the finish?

1. **Selection trap.** A script switching between ages 104 and 128 by bar finished a selected practice case in 8.544 s. It finished zero of 144 new trials. A specialist age switch at the third bar also missed its screening criterion. Four proposed fits were skipped.
2. **Is a better alternative present?** For Spring 960, 25 motor options on 24 starts raised the perfect-hindsight ceiling from 8 to only 10. A fixed option already achieved 10. On the eight highest final hurdles even hindsight gave zero. Stop before paying to learn that choice.
3. **Recovery.** In [Spring's rematch](results.md#two-ages-of-spring) Late retained a harder-course skill. Asking Early for guidance recovered standard performance while keeping much of that skill.
4. **Speed.** Hand off at 5.504 seconds or imitate the later output using 390 trainable parameters. The fitted student beat Early 639–7 but lost to the full handoff 184–412. Doubling the learned change (Kick) beat the handoff 639–22. A typical 26 ms margin changes many wins. The collection used 337,127 handoff commands and 338,302 for paired checks. Each of eight outputs received 1,024 updates of 256 rows. Together they took 52.10 s including parity checks. Simply averaging the actions yielded 93.8% legal, higher than Kick's 85.9%.
5. **Simpler explanation.** Extrapolate the difference of the two mean networks without fitting. Kick lost 411 and won 224 against it. Blend averaged both actors for four seconds, used Early until the cue and then Kick. It finished 725/768 versus 666 for Kick and 712 for Half, but lost 409 and won 352 versus Kick. The joint success criterion failed. The series closed.

## Can the opponent teach itself?

The runner's reaction to a fault depends on where it is in its stride. The rival sees motion immediately before announcing. Comparing its chosen times with the same times reassigned across starts tests alignment with the runner. Comparing with a practice-tuned timer tests whether any observation is needed. The first study succeeded against Relay alone.

Enumerating all 21 choices then let a student estimate the consequence of waiting. Compare with more PPO and with differentiating expected distance on the same table. This separates extra experience, extra information and the training objective. Restrict Notebook to outcomes already seen to test a cheaper source. Finally teach Switch and test Relay again. The [paired results](results.md#timing-and-defence) show gains from moderate memory, dependence on execution mode and the cost of new-only training.

On defence the response selector could delay revealing the warning while keeping physics fixed. Shuffling when the same warning occurred changed the fixed delay advantage from +0.96 to −2.61 m. The learned response failed to separate reliably from the tuned timer. It is premature to claim robust adversarial training.

## The Blind Medley

The original physics story asks who can handle a switch. Our new question is whether a runner can **learn from the version of itself that knows what just changed**. Earlier experiments removed warnings during PPO, taught an intervention timer or coached a delay selector with a fixed runner. This time the six motor commands themselves learn to change.

1. **Find room to learn.** Run the same Switch on eight matched starts in five events. Earth stays normal. Three tracks randomly switch after 3–7 seconds for 5–8 seconds, to 25% gravity, 5% friction or 35% left-leg drive. The fourth change goes from Earth to Moon to ice and back, varying each boundary by up to 1.2 seconds. On changed events the informed policy, with current readings but no warning, survived 22/32 versus 7/32 with the readings removed. Both saw identical motion through the first change. [Sensor probe](https://github.com/waseem-m/the-impossible-olympics/blob/a108fe4ae27ebea5d4d42d7ccc7f1f69d414ce1b/extras/surprise/PROBE.md).
2. **Control who teaches whom.** All four students begin as the runner without readings. Same Gaussian exploration, history, network, teacher computations, Adam opportunities and total decisions. Only the actor's learning signal varies. Coach adds motor advice to PPO. Copy uses that advice alone. Label adds direct supervision of the current law. PPO learns from reward alone. [Equations](reference.md#switch-without-the-gauge).
3. **Check what really happened during practice.** Falls ended many episodes before the hardest intervention. In the [first attempt](https://github.com/waseem-m/the-impossible-olympics/blob/a108fe4ae27ebea5d4d42d7ccc7f1f69d414ce1b/extras/surprise/PILOT.md) just 2–3% of the 65,536 decisions per fit encountered weak motors. Neither proposed teacher passed. The [second plan](https://github.com/waseem-m/the-impossible-olympics/blob/a108fe4ae27ebea5d4d42d7ccc7f1f69d414ce1b/extras/surprise/BALANCE.md) kept a physics clock running through resets. Exactly two of eight bodies now experience each law on every decision. Swaps always involve Earth. This also changes starting laws and transition patterns. We cannot assign any improvement to exposure alone.
4. **Test the combination.** At 65,536 and 131,072 decisions, score the existing eight development starts. At the mandatory last policy only, use 16 new matched starts per event. During the second practice schedule the learner never switches directly from Moon to ice. Its ancestor had practised medleys. Both practice seeds come from one Switch. This tests a new use of existing motor skills.
5. **Keep the stopping rule.** Across changes require at least 4 m more than Dark and 2 m more than PPO, a positive advantage over PPO for both practices and at most 5 m lost on Earth. Neither Coach nor Copy passed. The medley result is a useful clue, with no promotion to a larger study. [Results](results.md#the-blind-medley) · [Classroom race](https://github.com/waseem-m/the-impossible-olympics/blob/a108fe4ae27ebea5d4d42d7ccc7f1f69d414ce1b/extras/surprise/films/The_Blind_Medley.mp4).

[Next · Results](results.md)
