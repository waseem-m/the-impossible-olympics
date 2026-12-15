# The Impossible Olympics
### Can a runner learn to handle a surprise?

Train three mechanical cats for a race. Give one nothing but Earth, give the next four different tracks, and let the last switch tracks underneath its feet. Now turn down gravity at full speed. Would your favourite still win?

**The study asks a harder question than the race.** We paired two of the training schedules so that, at every decision, the learners received exactly the same number of samples from each physical condition. This lets us ask what happens when we rearrange the timing of experience.

## Start here

| Goal | Open or run |
|---|---|
| Read the project | [PDF report](report/Impossible_Olympics.pdf) · [Editable Word report](report/Impossible_Olympics.docx) · [Course alignment](COURSE.md) |
| Present in class | [Screening room](START_HERE.html) · [Check this computer](classroom/check.html) · [Interactive show](classroom/index.html) · [Printable presenter notes](classroom/Presenter.pdf) · [Timed script](classroom/SPEAKER.md) |
| Review the motion | [Training progression](stadium/video/growth.mp4) · [Five events](stadium/video/cup-moon.mp4) · [Biped test](stadium/video/stride.mp4) · [Bonus heat](stadium/video/loophole.mp4) · [Three rewards](stadium/video/rewards.mp4) |
| Run an experiment in front of the room | [Linux Live guide](live/README.md) · `./live/play --mode Biped --seed 82011` |
| Preview Live without installing it | [Live Cup](generated/showreel/live-cup.mp4) · [The leg experiments](generated/showreel/live-legs.mp4) · [All 13 modes with replay files](generated/display/20-81001/index.html) |
| Follow the calculations | [Figures with data](generated/figures/index.html) · [One complete worked comparison](DATA.md) · [Numbers by report page](generated/tables/report_values.csv) · [Training ledger](generated/tables/compute.csv) |
| Check or rerun the work | [Reproduction instructions](REPRODUCE.md) · `bash tools/reproduce.sh verify` · [Credits](CREDITS.md) |

The project folder on the original computer contains everything. For portable use, extract **Classroom** for the films, gallery, presentation and report. Extract **Research** separately for the code, evidence, editable report and Live app. The smaller **Source** package is for clean rebuilds. Run from an extracted folder. The player needs no web server. Research can use the films by copying `stadium/video` and `generated/showreel` from Classroom.

## Three questions and three different comparisons

1. **Who travels farther after a surprise?** On 16 new starts per trained trio, averaged across Moon, Butter and Sleepy, Blitz travelled 56.44 m, Atlas 48.81 m and Jolt 46.57 m. Jolt beat Atlas in three of eight independent training pairs. Blitz practised exclusively on Earth and had a different exposure budget.
2. **Does switching change their relative performance?** Reverse each surprise as well. Compare the two changing races with a pair of fixed races that have exactly the same exposure at every decision. Jolt trailed Atlas by 1.87 m in the balanced changing races and 2.83 m on the fixed tracks. The +0.96 m difference favoured Jolt in just four pairs. There is no dependable overall win for switching practice.
3. **Is it the controller or the starting state?** At the instant of change, give both policies each runner’s complete incoming state. Compare each continuation with and without the disturbance. On average the policy contribution was +1.26 m and the state contribution −0.30 m. From common states, Jolt’s deficit narrowed from 4.24 m to 2.98 m. A positive controller term can coexist with a slower controller. Strong interactions also make the symmetric split a convention.

### What happened on a second test?

Sleepy Leg initially looked convincing. All eight pairs gained relative to the fixed tracks, with a mean improvement of **2.45 m**. We recorded a [new decision rule](design/REPEAT_MOTOR.md) and reran exactly that test on sixteen independently trained pairs with 32 new starts each. The [second study](generated/tables/repeat_motor.csv) fell short. Six pairs improved, with a mean across all 16 of **−0.29 m**. Temporary power loss contributed −3.91 m in its direction, temporary restoration +3.33 m in the other. Across all three events the second group gave a mean balanced contrast of −0.46 m, including +0.05 m from the controller and −0.52 m from incoming states.

We then [exchanged the sets of starts](generated/figures/cohorts.png). The original policies retained +2.37 m on the later starts, while the new policies produced +0.05 m on the original starts. Averaging both orders of substitution attributes −2.53 m to changing the trained pairs and −0.21 m to changing the starts and timing. These figures explain the observed shift in rear-drive results. This follow-up reuses both test sets.

### The classroom race

Before class, run the [picture and sound check](classroom/check.html) in the extracted Classroom folder. It plays six seconds of training and checks the size, duration and a late frame of each local film. Press **Enter** in the [interactive show](classroom/index.html) to start the 14-minute presentation. Use **Right** to advance. **C** opens extra material, including **Try the PPO clipping rule**. Drag the likelihood ratio through 0.8 and 1.2 with the two measured advantages, then use **C** to return to the talk.

The five filmed events are one predetermined trio on separate show starts. The room chooses the order of the last two surprises. Both [Moon first](stadium/video/cup-moon.mp4) and [ice first](stadium/video/cup-ice.mp4) use the same fifth start. A tie to the centimetre splits occupied-rank points. Championship medals follow cumulative points. The show is one demonstration of the rules. The conclusions use every trained pair, including failed gaits.

## Why choose PPO?

A joint action is a vector of six continuous motor requests. Even five settings per motor would give 15,625 combinations. We sample from a Gaussian during learning, evaluate its joint density on the sampled request and bound the commands sent to the simulator. PPO uses a learned value, generalized advantage estimates and a clipped objective for repeated updates on each fresh rollout.

In a separate comparison with five paired training seeds, the original grid produced the following mean distances at 786,432 actions per learner.

| Method | Distance | Optimizer steps per 1,536 actions |
|---|---:|---:|
| Gaussian PPO with GAE | 40.68 m | 120 |
| REINFORCE | 9.06 m | 1 |
| REINFORCE with value baseline | 7.88 m | 1 |
| One-step actor–critic | 0.55 m | 1 |

PPO won all 15 paired comparisons at this simulation budget. A comparison of recipes does not isolate clipping. We also changed the number of passes, the advantage calculation and the clip width and tested a more frequently updated actor–critic. In a [wider learning-rate search](generated/tables/mc_extended_rates.csv), REINFORCE selected 0.006 and its baseline variant selected 0.003. On five new matched trios they averaged 3.18 and 9.17 m. PPO averaged 38.62 m and won all ten comparisons. The [algorithm race](stadium/video/methods.mp4) illustrates a single start. In the [PPO component tests](generated/tables/components_summary.csv), a single pass reduced the mean by 16.67 m. Replacing GAE with the one-step error cost 34.32 m and switching to the full return cost 20.46 m. Each change lost on all five seeds. Widening the clip interval cost 2.12 m on average but helped two seeds.

**How much exploration?** Initial Gaussian standard deviations of 0.223, 0.607 and 1.000 gave 30.15, 40.68 and 32.04 m with mean commands. The intermediate setting also scored 35.48 m when sampling during racing. More noise increased early motor saturation. The best of three values is a useful default under these settings. It does not establish a global optimum.

## When the fastest runner is upside down

One Atlas spent 10.11 s inverted on average across its Earth-start surprise races. We chose that seed after seeing the failure. On a separate all-ice start it [won the bonus heat](stadium/video/loophole.mp4), travelling 62.37 m. In the [replay with three rewards](stadium/video/rewards.mp4), the same motion earned just 0.38 m when we denied forward credit on inverted decisions. A new Atlas trained under that rule travelled 66.45 m without inverting. The first film measures motion at 100 Hz. The reward comparison samples decision endpoints at 20 Hz and still charges backward motion.

That one example overstates the typical improvement. On [eight fresh training triplets](generated/figures/reward.png) the upright rule added **1.27 credited metres** on average with six positive differences. Differences ranged from −22.08 to +16.59 m. Omitting one seed at a time gave means between −0.92 and +4.60 m. Average time inverted fell by 0.09 s, short of the 0.25 s target. A simple effort cost added 1.50 credited metres with five positive differences. We kept the original competition reward and all outcomes.

## The 20-second biped

Early walkers learned to hop. One controller shared between legs finished 99 of 100 test races without ever meeting the gait goal. Freezing its right leg and training a new left controller did not fix that behaviour. The eventual solution used a whole-body controller, fixed physical input units, a lower optimizer rate and validation that checks what the feet do.

* The primary target was 95 upright finishes in 100 new 20-second races. The stricter goal also required 50 m, 20 changes of the loaded leading foot and four such changes during the last five seconds.
* The selected walker achieved **95 finishes and 95 complete gait successes**, averaging **72.58 m** including falls. Its median was **64** supported lead changes. Another walker scored 96 on that same test. The selected policy stayed fixed because the choice had already been recorded.
* In [500 additional starts](generated/tables/reliability.csv), the same policy finished 493 and passed the full goal on every finish. The seven falls came after ten seconds. On the same first 100 perturbation directions, the walker passed 99 times at the original scale, 100 with double the perturbation and 99 at four times the scale. Requiring four successive support samples at 125 Hz kept all 493 successes. Requiring eight left 121. Of the 372 finishes excluded by this stronger rule, 336 still had 20 changes overall but too few late in the run.
* Four earlier training repeats achieved 59, 55, 0 and 0 full successes per 100 starts with a late taper. We then tested the exact selected schedule on **eight new training seeds**. Each 1,024-round parent continued for 480 rounds at two rates, starting with identical rollouts and fresh optimizers. Neither rate produced a policy with 95 full successes. One constant-rate run had 96 finishes and zero full successes. The lower rate changed full successes by −2.25 per 100 on average, helping two seeds, hurting four and tying two. It missed the predeclared benchmark for recommending the reduction alone. The selected policy runs reliably on new starts, while repeating its training from scratch remains unreliable.
* The [stride replay](stadium/video/stride.mp4) shows the visible difference. The [selection table](generated/tables/selection.csv) includes checkpoints that did not advance. The [paired rerun](generated/tables/walker_forks.csv) tests the actual two-stage schedule against a constant learning rate without selecting any checkpoints.

The main cat study uses 12.8-second races, 40% gravity, 25% friction and 35% rear drive. The **separate Live exhibition** uses athletes trained on a 20-second clock and stages the Cup with 25% gravity, 5% friction and 35% rear drive. The 40–100 s modes run continuously on a rescaled clock. No 100-second policy was trained. On the [same 20 starts](generated/tables/lengths.csv) the selected biped finished 20, 20, 18, 18 and 17 times at 20, 40, 60, 80 and 100 seconds, respectively. Each run uses a single reset.

Across three training trios, the [20-second cat test](generated/tables/endurance_overall.csv) on 20 separate starts per event found that the five-event mean rose from 84.78 to 97.69 m for Blitz, 52.41 to 65.32 m for Atlas and 65.81 to 97.31 m for Jolt. The comparison changes training time and learning rate together. The Live Cup uses the predetermined trio with training seed 101.

## What was checked

* The [training ledger](generated/tables/ledger.csv) accounts for **404,422,656 decisions** across 297 training segments and 28,966,400 optimizer updates. The sum of individual training intervals was 69.6 worker hours. Many workers ran simultaneously. The ledger excludes interim evaluations outside training, film production, tests and deliberate duplicates.
* A [second implementation](tools/replay.py) reads the model XML and actor weights directly. It reproduced the hashes of entire state and action sequences for 26,624 natural races and 55,296 controller handoffs. Of the latter, 27,648 switched from one controller to the other. All were replayed from reset. A separate check [recomputed the reward trials](tools/replay_rewards.py) on all 2,883 starts and policy combinations.
* A clean source checkout also rebuilt both policies in one tuning pair for 512 uninterrupted rounds. The original search resumed each at 256. All 12 saved checkpoints per policy and all 1,024 training rows matched, ignoring elapsed times. This tests the restart and reproducibility on this computer.
* On the Linux dummy display the 1080p Relay ran at [57.1 fps](generated/display/20-81001/benchmark.json). Display checks exercised every Live mode. The [presenter guide](classroom/Presenter.pdf) and all videos were checked offline. Browser navigation was tested with a simulated DOM. Confirm video playback, sound and fullscreen on the actual classroom computer.
* Use `bash tools/reproduce.sh replay` in Research to reproduce [one complete example](DATA.md) in seconds after setup. The [full instructions](REPRODUCE.md) separate checks of saved data from training. The audit trail is local, with no external preregistration.

## How the code fits together

| Layer | Main files |
|---|---|
| Experimental rules | [Study history](design/README.md), [decisions](design/DECISIONS.md), [locked seeds and settings](design/lock.json), [motor replication](design/REPEAT_MOTOR.md), [walker selection](design/WALKER_SELECTION.md) |
| Dynamics and learning | [Race environment](core/arena.py), [PPO and three comparison updates](learning.py), [training controller](batch.py), [one-step cadence](cadence.py) |
| Paired analysis | [Restoration and handoffs](crossed.py), [aggregation](results.py), [fresh cohort](replicate.py), [crossed starts](banks.py), [independent checks](verify.py), [direct MuJoCo replay](tools/replay.py) |
| Follow-ups | [Exploration](exploration.py), [baseline variance](variance.py), [PPO components](components.py), [reward alignment](credit.py) |
| Biped and Live | [Training](walk.py), [gait definitions](steps.py), [selection](walker_select.py), [reliability](reliability.py), [20-second training](endurance.py), [time extension](lengths.py) |
| Presentation | [Film capture](stadium/film.py), [broadcast](stadium/broadcast.py), [plot builder](tools/figures.py), [player](classroom/booth.js), [report builder](paper/report.py) |

The simulations, film cuts and hypotheses are versioned separately from the earlier pilots. The work is team-neutral and records substantial AI assistance. Individual authorship and contributions must be supplied accurately by the project team before submission.
