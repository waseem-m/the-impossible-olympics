# The Impossible Olympics

**[Open the team task tracker in Google Sheets](https://docs.google.com/spreadsheets/d/1ZEzoqhpPXJ-ROaPxwZI-f-eOp973a7EnRkMDRm6BYFM/edit?gid=0#gid=0)** · Tasks, owners, deadlines and status · [Project roadmap](ROADMAP.md)

**Robust reinforcement learning in two sports.** How can an athlete keep performing when the conditions change? In **running**, change gravity, traction or motor power in the middle of a stride. In **hurdles**, raise the bars, move them apart or combine both changes. We compare training schedules, test a learned opponent and ask when athletes can teach themselves. A swimming race shows how a scoring rule can reverse a winner.

**31 December · 09:45–09:55 Israel time.** [Start here](docs/tier1/START_HERE.html) · [Study both questions](docs/tier1/STUDY.html) · [Rehearsal script](docs/tier1/REHEARSE.html) · [Classroom player](docs/tier1/OPEN.html) · [Course paper](docs/tier1/Report.pdf) · [Research report](docs/rl-study/README.md) · [Reproduce the talk](docs/tier1/README.md) · [Run the models](extras/tier1/COURSE.md)

Open the HTML files from a local copy in a browser. The player contains recorded demonstrations. For a new live competition, launch `./extras/tier1/play` after [setup](extras/tier1/COURSE.md). The Arena computes fresh MuJoCo trajectories, using the trained policies on each control step. The two sports, archived comparisons and current evidence each keep their own rules.

[Find the videos](WATCH.html) &nbsp;·&nbsp; [Play the competition](finals/SCREENING.md) &nbsp;·&nbsp; [Running study · PDF](finals/report/Impossible_Olympics.pdf) &nbsp;·&nbsp; [Methods taught in the course](finals/COURSE.md) &nbsp;·&nbsp; [Specialist report · PDF](extras/output/pdf/Specialist_Events.pdf) &nbsp;·&nbsp; [Offline field lab](demo/index.html)

![One learned biped at three different jump peaks. Floor gaps of 43, 64 and 86 cm on filmed start 81001.](demo/biped.jpg)

*One selected demonstration. Each lane freezes at its own peak. The number measures the lowest body point above the floor. To count a jump, the whole body must pass without touching the hurdle, the flight must cover the crossing and the athlete must land on its feet.*

## Put a runner through the Olympic Academy

Would you practise full races, start with low hurdles or learn one skill at a time? Open **`extras/academy/classroom/index.html`** after extraction. Vote on a coach, watch the class compete and inspect a disputed jump. For live races run `extras/academy/play` with the project interpreter. Press C to race two copies of one athlete under different clock cues.

[Academy guide](extras/academy/README.md) · [Study PDF](extras/output/pdf/Academy_Study.pdf) · [Learning curves](extras/academy/classroom/Report_Card.html) · [Live controls](extras/academy/DEPLOYMENT.md) · [Reproduction](extras/academy/REPRODUCE.md)

## Watch the original five events

After extracting the checkout, open **`finals/classroom/index.html`** and select **Race only**. Pick a champion and vote on the Medley order. **Start the show** includes the course presentation and the live PPO calculation. **Chapters** includes the ghost replay and controller handoffs. The [screening guide](finals/SCREENING.md) has controls and links to the [presenter notes](finals/classroom/Presenter.pdf) and [figure gallery](finals/generated/figures/index.html). All 14 clips keep their original frame counts, 50 fps and audio, with 720p video to keep the checkout manageable.

## Let the audience change a race

Launch `extras/arena_runtime/play` for the [Live Arena](extras/arena_runtime/README.md). Pick checkpoints, change the track and intervene while the trained policies control MuJoCo. Replay the same start with the crowd's decisions removed. [See the 53-second demonstration](extras/arena_runtime/films/The_Crowd_Experiment.mp4) or [inspect the replay checks](extras/arena_runtime/CHECKS.md).

## Find the swimming and hurdle videos

Open **`WATCH.html`** in the extracted folder. Click any picture to watch the race. For questions and slow motion open **`demo/videos.html`**. To watch one film directly from this repository, click its name below and use GitHub’s download button. The [video folder](demo/films/) contains 17 specialist films.

**Full races** &nbsp; [Swimming](demo/films/race-pool.mp4) · [Cat hurdles](demo/films/race-cat.mp4) · [Biped hurdles](demo/films/race-walk.mp4)

**Biped running** &nbsp; [Earth](demo/films/race-earth.mp4) · [Low gravity](demo/films/race-moon.mp4) · [Ice](demo/films/race-ice.mp4) · [Weak leg](demo/films/race-leg.mp4) · [Medley](demo/films/race-mix.mp4)

All eight races use development start 81001. Each 20-second simulation has three independent lanes. Compare the exhibition with the 100-start [scorebook](demo/scorebook.html) or [summary tables](extras/results/analysis/).

| Swimming | Jumping | Contact |
| --- | --- | --- |
| [Three swimmers](demo/films/race-pool.mp4) | [Cat · 12, 26, 40 cm](demo/films/height-gauge-81001.mp4) | [Foot camera](demo/films/photo-review.mp4) |
| [Which point wins?](demo/films/pool-lens.mp4) | [Biped · 12, 26, 40 cm](demo/films/height-shuffled-81001.mp4) | [Collision physics](demo/films/collision-test.mp4) |
| [Interactive race](demo/swim.html) | [Seven high hurdles](demo/films/seven.mp4) | [Jump criteria](extras/METHODS.md) |

In [One centimetre](demo/films/one-centimetre.mp4), compare two identical jumps over 41 and 42 cm. At 4.688 s the poses still match. By 4.690 s one runner has touched the box. In the [foot camera](demo/height.html?start=walk-shuffled-81001&cm=42&mode=sensor&at=impact) change the reading and see what happens.

In **Which point wins?**, Orange and Blue have the same initial weights and number of updates. At one second, Orange leads by the simulator’s root point. Changing only the scoring point to centre of mass gives Blue a 1.2 cm lead on the very same frame. The film ends with nine saved checkpoints per swimmer. This separate matched pair shares the exhibition start with the three-swimmer race. [How we measured it](extras/design/DISCOUNT.md)

### Do they jump higher for a taller hurdle?

Watch the two selected height specialists, [Gauge the cat](demo/films/gauge-jumps.mp4) and [Leap the biped](demo/films/leap-jumps.mp4). They differ from the seven-bar racers and the earlier filmed checkpoints.

For each start, we removed the obstacle and changed the height reading from 12 to 26 to 40 cm. We required the peak gap between the floor and the lowest part of the body to rise by at least 1 cm at **both** steps. We also required a clean jump over each of the three real hurdles on the same start. Gauge passed both tests on **91 of 100** starts and Leap on **83 of 100**.

Does the change help? With the real hurdle fixed at 40 cm, Gauge made 95 jumps when told the truth and zero when told 12 cm. Leap made 100 and 60. On filmed start 81001, Leap cleared it even with the wrong reading. Gauge cleared all three real heights, but its first increase in peak gap was only 0.76 cm. The films show why both tests matter. [Check the counts](extras/results/analysis/response_summary.csv).

### How typical were the films?

The eight full races use start 81001. The numbers below use 100 different starts, 94001–94100. Each row compares frozen policies on the same starts. The training and checkpoint search used separate sets.

| Event | Measured result |
| --- | --- |
| Swimming | Surge averaged 7.04 m of centre-of-mass travel in 20 seconds. The earlier front-point policy averaged 0.82 m. The report also compares five matched training pairs to isolate the reward change. |
| Cat hurdles | Vault averaged 5.92 verified jumps over seven solid barriers, 30–42 cm tall. Vault finished with all seven on 68 starts. A check between physics steps also cleared 65 of those runs. |
| Biped hurdles | Spring averaged 4.89 verified jumps, stayed up for 20 seconds on 63 starts and finished with all seven on 27. All 27 passed the additional check. |
| Biped running | Out of 100, the shared runner and each event specialist finished 81 and 83 times on the Moon, 70 and 71 on ice, 66 and 88 with reduced drive, and 52 and 75 in the Medley. |

A bigger jump can be useful without precise height information. On the high courses, always telling Vault “40 cm” gave 6.28 verified jumps per race. Always telling Spring “26 cm” gave 4.99. Both means slightly exceed the corresponding true-reading means. To see how the reading changes a jump, compare the same first obstacle with two different readings before interpreting a whole race.

The additional collision check linearly interpolates joint coordinates and bounds the distance from every moving body part to the hurdle. It flagged three of Vault’s perfect runs and none of the 23 credited jumps in the two filmed hurdle races. The official simulation scores remain unchanged. [Open the check](extras/results/checks/clearance/sensitivity.csv) or [inspect the film results](extras/results/checks/clearance/films.csv).

## Try the specialist events in 60 seconds

1. Download and extract the repository or clone it. Open **`demo/index.html`** on your computer. Keep the folders together. GitHub's file view shows HTML as text.
2. Choose **Call the jump**. Predict what will happen at 12, 26 and 40 cm. Then keep the physical hurdle at 40 cm and change just the height reading.
3. Try **Seven solid hurdles**, switch the start and look for a reversal. Or compare the swimmer's leading point with its whole-body centre of mass.

The seven activities play recorded simulation trajectories, including slow motion and foot cameras. They work locally without a server, Python, network requests or a GPU. These examples were selected for teaching. The reports use many starts and separate training repetitions.

## What did the running experiment show?

| Athlete | Practice |
| --- | --- |
| Blitz | Earth throughout |
| Atlas | Different physical conditions between races |
| Jolt | Physical changes within a race |

Atlas and Jolt received **exactly matched exposure at every training decision**. The only intended difference was how the conditions were arranged over time. Eight separately trained pairs entered the first comparison.

* **Distance after a surprise.** Atlas averaged 48.81 m and Jolt 46.57 m. Jolt won three of eight pairs. Blitz averaged 56.44 m with a different exposure budget.
* **Specificity.** Reversing each change and balancing the comparison against fixed tracks gave a 0.96 m relative gain. It favoured Jolt in four pairs. The evidence for a general benefit was weak.
* **Controller swaps.** Continuing both controllers from identical saved states split that 0.96 m into +1.26 m from controller choice and −0.30 m from incoming states, using a symmetric allocation of interactions. The controller component measures relative sensitivity to a disturbance. It does not establish a faster runner.
* **Replication.** All eight pairs first favoured switching in the balanced motor comparison. The effect changed from +2.45 m to −0.29 m across 16 fresh training pairs. [Replication plan](finals/design/REPEAT_MOTOR.md) · [Study and limitations](finals/report/Impossible_Olympics.pdf)

## Run the learned policies

The Linux desktop app runs the physics and policies locally. For the tested environment use Python 3.12, the SDL2 shared library and the checked-in launch scripts. The two trees share the same Python requirements. Run from the repository root.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0
.venv/bin/python -m pip install -r extras/requirements.txt
./finals/live/play --mode Biped --seed 81001
./extras/play --event walk --audience
./extras/play --event pool
```

The main study uses **12.8 s** races. Live uses separate **20 s** development athletes. Durations above 20 s are endurance demonstrations. [Live controls](finals/live/README.md) · [Main reconstruction guide](finals/REPRODUCE.md) · [Specialists](extras/README.md)

## Verify a checkout

```bash
python3 extras/tools/source_edition.py --verify
./extras/academy/check_release
./finals/run -m unittest discover -s tests -v
./extras/run -m unittest discover -s tests -v
./finals/live/play --mode Biped --seed 81001 --smoke
./extras/run tools/verify.py --edition github --replay
```

The first command checks file hashes and local links, then exercises both voting routes and the seven field lab players using Node.js. Pass `--media` to decode all films with FFmpeg. Pass `--no-node` for just the file checks. These commands leave the weights alone. The extension includes small read-only regression fixtures under `extras/tests/fixtures`. They are separate from training outputs.

## What is included?

* **[finals](finals/)** contains the original source release, main report and Live roster. Its source manifest still covers the original files.
* **[extras](extras/)** contains the specialist extension, frozen roster, [training ledger](extras/results/ledger/cost.csv) and [protocols](extras/design/). The height sensor, visible distance, physical collisions, rewards and limits are specified in [Methods](extras/METHODS.md).
* **[demo](demo/)** is the compact, self-contained replay selection for this checkout. The full-resolution classroom videos, per-trial evidence and training history are separate local releases. References to generated assets in the underlying research guides refer to those releases.

The main study compares policy-gradient methods including REINFORCE, actor–critic updates and Gaussian PPO. Specialist training uses Gaussian PPO with generalized advantage estimation. MuJoCo, the stadium renderer and scoring are engineering components.

[Methodology scope and proposed adversarial timing experiment](METHODOLOGY.md)

University of Haifa · Reinforcement learning · Team-neutral edition. Developed with substantial ChatGPT and Codex assistance. See [main credits](finals/CREDITS.md) and [extension credits](extras/CREDITS.md) for dependencies, artwork, fonts and licenses.
