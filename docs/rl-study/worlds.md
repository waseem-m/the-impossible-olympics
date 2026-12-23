[Report home](README.md) · [Methods](methods.md) · [Athletes](athletes.md) · [Study index](index.md) · [Roadmap](roadmap.md)

# 1 · What counts as learning a sport?

**How can an athlete keep performing when the conditions change?** This is a question about robust reinforcement learning. In running, we change the forces during a stride. In hurdles, we change the height of the bar or the distance available for the next jump. Success in one sport says little about success in the other.

Imagine two runners. The first travels 100 metres on Earth and 80 metres after a surprise. The second travels 60 on Earth and 59 after a surprise. Who coped better? The first went farther. The second lost less. We name the conditions, report absolute performance and compare changes on the same starting poses. For hurdle races we also keep each pass and failure paired. A steady average can conceal a different set of winners. These are empirical tests over defined conditions. They give no guarantee against the worst imaginable challenge.

Think of a coach choosing three things. The coach can change what the athlete practises, what counts as progress and what information the athlete gets. The examiner then judges observable behaviour under fixed rules. An improvement in practice return answers the coach's question only if it survives the exam.

```mermaid
flowchart TD
 A["Can changes during practice help?"] --> B["Match physics exposure and swap controllers"]
 B --> C["Which movements actually count?"]
 C --> D["Compare pool rewards and hurdle sensors"]
 D --> E["Teach separate skills or train directly?"]
 E --> F["Never acquired a skill"]
 E --> G["Lost an acquired skill"]
 F --> H["Ask Spring or search successful attempts"]
 G --> I["Replay earlier predictions"]
 H --> J["Can a rival learn from unchosen outcomes?"]
 I --> J
 B --> K["Remove the live physics gauge"]
 I --> K
 K --> L["Can a runner read the change from its own motion?"]
```

This is a map of the questions. Some studies ran concurrently. The early work established locomotion, controlled changes in physics and comparisons of learning algorithms. The specialist period added new bodies, tasks and measurement problems. The Academy replaced selected demonstrations with matched training schedules. The subsequent work separates acquisition, retention, recovery and improvement. The rival changes the role of the learner from motor control to timing.

## 2 · What the simulator exposes

A **body** determines joints and dynamics. A **sport** determines the scoring problem. A **condition** changes part of the transition law, such as gravity. A **lesson** changes what the learner practises. Moon racing is still running. Cats and bipeds can compete in hurdles without sharing compatible networks. The cat is a planar articulated HalfCheetah, with front and rear leg chains. It is not a simulated four-legged house cat.

| Body and task | Policy inputs and control | Reward during practice | Test and stopping rule |
|---|---|---|---|
| HalfCheetah, original running | 8 pose values excluding absolute horizontal position, 9 velocities, 3 physics cues and clock. Six motor commands at 20 Hz. | Forward displacement, with separate alternatives for posture and contact. | 256 decisions or 12.8 s. Distance includes unconventional gaits. No early disqualification for inversion. |
| HalfCheetah, long races and jumping | 400 periods in 20 s. Hurdle variants add local distance bins, measured height, geometry or interactions. | Displacement plus selected posture, progress, clearance and collision terms. Some training schedules stop after tilt or contact. | Seven-bar trials score each verified jump. A cat can tumble and continue. The separate 80 m event disqualifies illegal crossings. |
| Walker2d, running and hurdle specialists | Eight pose components, nine velocities, countdown and variant-specific inputs. Six leg commands each 8 ms in the normal controller. Some studies hold commands for several periods. | Speed plus survival, less effort, with optional posture, calm movement, support alternation, takeoff and follow-through bonuses. | Up to 20 s. A fall stops progress, with displacement held fixed. Torso height must stay within (0.8, 2.0) m and absolute pitch below 1 radian. |
| Three-link Swimmer | Three angles, five velocities, clock. Some add heading sine/cosine or lateral displacement. Two commands per 40 ms. | Root or centre-of-mass velocity less 0.0001 times squared command norm. Lane variants also charge 0.07 times squared lateral drift. | 500 periods, 20 s. Forward centre-of-mass displacement and lateral drift. Bending changes the root’s position relative to the body. |
| Walker2d, Academy | 64 numbers describing body, clock, command, offset and local obstacles. Six commands at 125 Hz. No future pushes, global course map or examiner label. | Version 2 lesson rewards below. | Station, track or obstacle exam. Any fall ends the attempt. Scoring uses recorded motion independent of shaped return. |
| Timing rival | Observes a one-hot time, torso height, tilt, forward and vertical speed, angular velocity and two foot-load flags. Two choices, wait or announce. | Zero until termination, then negative runner distance divided by 20. | One warning. Lower runner distance wins. The rival neither controls the joints nor chooses fault strength. |
| Warning response | Separate selector on available runner state at the warning. Six choices of delay, including immediate and complete withholding during the warning. | Learn a choice from simulated consequences to maximize distance. | Same physical disturbance. Only the time the frozen runner receives the warning changes. |
| Switch after losing the gauge | Body motion and time, plus 16 transitions with the runner's requested actions. No actual or future law. Six commands every 8 ms. | Native locomotion reward and, in the teacher arms, a separate target for the motor policy. | 20 s or fall. Report endurance and displacement separately. Include Earth, single disturbances and an unannounced medley. |

### What the specialist variants add

The older [specialist rules](../../extras/METHODS.md) use 11 cm deep, 70 cm wide solid boxes. Local distance features interpolate between bins 0.4 m apart from 3.6 m ahead to as far as 1.6 m behind. The high-course height feature uses 2.5 times the measured height in metres times the input gain. Some variants add foot geometry, products with pose and range, or time to arrival using a speed floor of 1.4 m/s. A continuation can zero new input weights so its first outputs are unchanged. Some fits train only sensory coefficients and exploration spread in the actor while leaving the critic trainable.

Cat practice subtracts a configurable multiple of one minus the cosine of pitch from horizontal displacement. A biped starts from speed plus survival less 0.001 times squared motor norm and any fall penalty. Its optional posture cost scales pitch squared plus a quarter of squared height deviation from 1.25 m. Calm-motion shaping uses vertical speed squared plus 0.14 times squared pitch rate. A clean approach, complete passage and remaining upright another 0.28 s can all be rewarded. Practice proxies can be revoked or disagreed with by the judge.

Seven-bar evaluation checks trailing clearance, prior support, an uninterrupted 80 ms flight with a 1.5 cm gap, foot contact within 250 ms and 200 ms follow-through. Pitch during this window must remain below 1 radian in magnitude for Walker and 1.35 for the cat. Obstacles beyond a fall remain in the denominator. A loaded lead change requires a foot at least 10 cm ahead bearing at least 10% of body weight with the other foot below that load. This stricter gait measure is distinct from standing and ordinary finish rates.

### The two sets of physical conditions

| Condition | Original matched cat study | Twenty-second events |
|---|---|---|
| Earth | Native body parameters | Native body parameters |
| Moon | Gravity ×0.40 | Gravity ×0.25 |
| Ice / Butter Track | Friction ×0.25 | Friction ×0.05 |
| Sleepy Leg | Rear drive ×0.35 | Cat rear or biped left drive ×0.35 |
| Change | Paired fixed and reversed three-part schedules. First switch around steps 48–88, second around 144–184. | In biped singles, change at 5 s and restore at 12 s. Medley gives 5 s each of Earth, Moon, ice, Earth. |
| Additional variation | Fixed tracks, Earth departures and returns, opposite direction, six orders of paired disturbances. | Biped specialists may see a 2 s announcement. Silent and delayed cues test reliance. The longer cat Cup also supports reversing Moon and ice. |

Carry pose and velocity through a change. Gravity alters flight time, friction changes available traction, and weak drive breaks the learned relationship between a command and its effect. Matching the number of samples per world controls exposure but leaves different preceding states. Controller swaps put both policies at the same decision point. A swap between incompatible bodies would have no such interpretation.

### Academy examination card

| Internal name | What to do | Why the test matters |
|---|---|---|
| stand | During the last 0.4 s of a 3 s trial, settle quietly upright near the origin. | A runner can stay upright yet fail by leaving. |
| recover | Regain that pose after an unannounced 80 ms push from either direction. | Perturbations expose fragile balance. |
| run / endure | Remain upright through 8 or 20 s and cover at least 16 or 40 m respectively. Measure support changes separately. | Hopping can pass the distance test. |
| up | Produce a timed vertical jump and settle back near the mark. | Vertical lift can conflict with horizontal momentum. |
| stride | Cross three sensed markers with legal flight and landings. No solid bars. | Tests coordination and cues without collision. |
| low / medium | Same basic track with heights scaled by 0.33 or 0.67 and rounded to centimetres. | Tests increasing difficulty. |
| race | Finish 24 m in 12 s with three legal jumps. Bars at 6, 13 and 20 m. Permute 12, 22 and 32 cm equally over 96 keys. | A single error invalidates the chain. |
| tour / long | Move bars to 5.5, 13.5 and 20 m and add 3 cm, or use seven bars along 80 m with a 30 s deadline. | Tests transfer to changed heights, spacing and longer sequences. |

In the Academy exam a hurdle needs prior support, at least 80 ms of continuous whole-body flight at least 1.5 cm above the floor spanning torso crossing, clearance of the trailing body without contact, a foot landing within 250 ms of flight ending and 200 ms of follow-up without falling. Solver contacts and independent geometry checks supplement each other. The older specialist seven-bar score uses its [own body-specific rules](../../extras/METHODS.md). The [80 m cat race](../../extras/sprint80/DESIGN.md) requires all seven clean jumps and a legal arrival by 30 s. Neither is interchangeable with the Academy exam.

**What the Academy optimizes.** Multiply the following total by 0.06. Charge 0.001 times squared executed action, 20 for falling and 80 per first hit on each obstacle. Station terms reward stillness and penalize displacement and tilt. The vertical cue rewards improvement in timed lift. Forward movement starts at 1.45 plus speed less tilt and height costs. Add 24 for qualifying support switches after the first lead. Reward new forward progress while rising and clearing, a 300-point proxy for sufficiently airborne clean passage, and stability after passage. The proxy can disagree with the examiner. See [the implementation](../../extras/academy/environment.py) and [exam](../../extras/academy/exam.py).

**Randomization.** Keys determine repeatable starting perturbations, course order and event-specific changes. Within an exam, each candidate gets the same keys. Training and evaluation streams differ. Once a model falls it cannot accumulate more motion. Reporting speed only for legal finishers selects survivors. Timing comparisons therefore separate paired legal times, wins, disqualifications and double failures.

[Next · Who trained with whom?](athletes.md)
