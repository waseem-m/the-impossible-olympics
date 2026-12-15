# How high is high enough?

Use [the cinema](START_HERE.html) on a local computer. Press **F** for fullscreen video, **Space** to play or pause and **← / →** to move between films. If the video itself has focus the browser’s native controls take precedence. The result starts hidden. Use **Show result** after the audience has voted. [Check picture and sound](check.html) before class.

For the original running study use its own presentation. The **combined classroom** package contains a timed route with the 90-second height test already in the talk. It includes a separate **Specialists** route for full races and optional chapters for questions. Avoid appending the entire extra programme to a 15-minute talk.

## Four useful moments

| Film | Pause on the video clock | Ask the room |
|---|---|---|
| [Which point wins?](films/pool-lens.mp4) | 0:08, while the clock in the pool reads 1.00 s | What would you reward, the white ring or the gold cross? |
| [Foot camera](films/photo-review.mp4) | 0:06, with zero on both crossing clocks | Which runner hits the bar? The entire body will have to pass. |
| [One centimetre](films/one-centimetre.mp4) | 0:08, with both feet in close-up | Will both copies clear their hurdles in the next 2 ms? |
| [Cat jumps](films/height-gauge-81001.mp4) | 0:12, as all three physical bars become 40 cm | Which copy will make it if the first two still get the small readings? |

**Swimming.** On exactly the same frame Orange leads by ring travel, 0.838 to 0.202 m. By centre of mass Blue leads 0.143 to 0.131 m. Let the race play. The controller rewarded for the body finishes ahead even by root travel. A reward can make early turning attractive. The film alone cannot tell us why an optimiser settled on that stroke. [Change the point, discount or training pair](swim.html) to separate those questions.

**Foot camera.** Both bipeds are told 12 cm on a 40 cm hurdle. At torso crossing the lowest body points are 40.9 and 28.2 cm above the ground. The apparently higher runner hits during the two-millisecond step beginning 86 ms later. The lower runner clears, passing within 16.2 mm of the bar in the recorded poses. Position and timing matter. The clocks are aligned to each runner’s own crossing. The second half gives them truthful readings.

**One centimetre.** The same biped from the three-height film can clear 41 cm while being told 12. At 42 cm the trailing foot hits. Both copies have the same pose through 4.688 s. The simulator detects a hit during the next integration step. With a true reading this biped clears 42 cm. All three runs end in later falls. Try [41 cm](height.html?start=walk-shuffled-81001&mode=sensor&cm=41) and [42 cm](height.html?start=walk-shuffled-81001&mode=sensor&cm=42&at=impact) yourself.

**Cat.** The high-reading copy clears the real 40 cm box. The other two hit it. The freeze at the end of each half shows a different instant for each athlete. Follow with [the missing box](films/marker-cat.mp4). The sensor still reports the height but the target obstacle cannot push back. Call that a movement response. The scored race always uses physical collisions.

## Choose the question, then the evidence

| Question | Short route | What to say |
|---|---|---|
| Can one policy adapt its jump? | [90 seconds](films/Classroom_90.mp4) · [interactive vote](challenge.html) | A single controller is copied across lanes. Tests on unchanged solid obstacles measure useful changes in behaviour. |
| What did the selected height specialists learn? | [Gauge](films/gauge-jumps.mp4) · [Leap](films/leap-jumps.mp4) | Fix a 40 cm hurdle and change just the reading. On this start both lower readings make Gauge hit it. Leap still clears it. Use page 2 of the report for the 100-start comparison. |
| Does it work for both bodies? | [Cat](films/race-cat.mp4) · [Biped](films/race-walk.mp4) | The full races include all seven 30–42 cm hurdles. Running into a barrier disqualifies the jump. Count unreached obstacles as zero. |
| Does greater lift guarantee success? | [Biped](films/height-shuffled-81001.mp4) · [change the run-up](height.html?start=place-biped-81001-120&x=10&cm=40) | The peak is the maximum gap between the floor and the lowest body point near the bar. A higher gap can occur too early. |
| Can the change come too late? | [The late call](practice-late.html) · [timing sweep](late.html) | Start with 12 cm on a real 40 cm box. Compare a correction at 1.2 m to one at 0.6 m on the filmed cat. Then check the larger sample. |
| Did the network learn it? | [Training room](progress.html) · [first command](height.html) | Stop at the first informative observation. Check the common approach, then inspect how the six mean joint commands change with the reading. |
| Can an excellent highlight mislead? | [Seven up](films/seven.mp4) · [Truth or twelve?](films/reversal.mp4) | These are selected examples. Compare a perfect looking run to all the starts. The same weights can even benefit from a false reading on a particular layout. |
| Who won the pool race? | [Full swim](films/race-pool.mp4) · [results](scorebook.html?event=pool) | The three-way race scores whole-body motion. These are different checkpoints from the controlled, two-swimmer close-up. |
| Does a biped need advance notice? | [Weak leg](films/race-leg.mp4) · [switch off the warning](weather.html?event=leg) | First silence the cue on the same controller. A separate matched training contrast addresses learning with and without notice. |

## Hand the controls to the room

For a browser-only session, ask a student to choose a number on the [height slider](height.html). Switch between the true reading and a low reading at the same physical height. The [seven-bar replay](course.html) shows how later landings can change as a consequence. **Every start counts** in the [scorebook](scorebook.html). Use both a successful start and a fall when available.

On Linux the [Live stadium](live/README.md) can instead run a new simulation. Start in the `extras` directory.

```bash
./play --event walk --audience
./play --event cat --lab 3 --audience
./play --event mix
```

1. For the biped, press Space. The simulation stops before the height is visible. Have the audience choose **L**, **M** or **H**. Press Enter to lock in the height. The machine verifies the entire approach from reset before continuing. A fall stays a fall.
2. With the cat in laboratory mode 3, the physical bar stays 40 cm tall. Let the room choose what the middle runner sees. The other copies receive 12 and 40 cm. The **J** and **K** keys step between obstacles in the replay. Use **Z** to magnify.
3. In biped running press **1**, **2** or **3** for low gravity, ice or reduced left-leg drive. Press **A** to return to the schedule. A manual change has no advance announcement. It is an exhibition only.

## Timing and interpretation

The [eight events](films/Extra_Events.mp4) run for 4:04 including introductions. All full race films use development start 81001. The biped single changes last from 5 to 12 seconds. Measure restoration over seconds 12 to 14. In the Medley Earth returns at 15 s. Use 15 to 17 s. A fallen biped earns no further distance. The track is planar and the swimmer is a three-link robot. There is no human biomechanics or open-water claim.

The selected high-course runner and height demonstrator can differ. The two checkpoints in the short teaching reel were chosen before the final run. They each also receive a 100-start test. Use the [report](output/pdf/Specialist_Events.pdf) for the exact policies and paired results. The experimental unit for a comparison of training recipes is the training repetition. Ten branches of one start do not give ten independent learners.
