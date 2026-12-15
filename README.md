# The Impossible Olympics

**[Open the team task tracker in Google Sheets](https://docs.google.com/spreadsheets/d/1ZEzoqhpPXJ-ROaPxwZI-f-eOp973a7EnRkMDRm6BYFM/edit?gid=0#gid=0)** · Tasks, owners, deadlines and status · [Project roadmap](ROADMAP.md)

**Can a runner learn to handle a surprise by practising when the physics changes?** Three mechanical cats compete in MuJoCo. Turn down gravity, take away traction or cut the rear motors mid-stride. In the specialist events, a biped and a cat meet solid hurdles, and two different rewards decide what it means to win a swim.

[Play the competition](finals/SCREENING.md) &nbsp;·&nbsp; [Running study · PDF](finals/report/Impossible_Olympics.pdf) &nbsp;·&nbsp; [Methods taught in the course](finals/COURSE.md) &nbsp;·&nbsp; [Specialist design](extras/METHODS.md) &nbsp;·&nbsp; [Offline field lab](demo/index.html)

![One learned biped at three different jump peaks. Floor gaps of 43, 64 and 86 cm on filmed start 81001.](demo/biped.jpg)

*One selected demonstration. Each lane freezes at its own peak. The number measures the lowest body point above the floor. To count a jump, the whole body must pass without touching the hurdle, the flight must cover the crossing and the athlete must land on its feet.*

## Watch the original five events

After extracting the checkout, open **`finals/classroom/index.html`** and select **Race only**. Pick a champion and vote on the Medley order. **Start the show** includes the course presentation and the live PPO calculation. **Chapters** includes the ghost replay and controller handoffs. The [screening guide](finals/SCREENING.md) has controls and links to the [presenter notes](finals/classroom/Presenter.pdf) and [figure gallery](finals/generated/figures/index.html). All 14 clips keep their original frame counts, 50 fps and audio, with 720p video to keep the checkout manageable.

## Find the swimming and hurdle videos

Open **`demo/videos.html`** after extraction for an offline player with slow-motion footage, questions and results. For a single film, download an MP4 directly from [the video folder](demo/films/).

**Full races** &nbsp; [Swimming](demo/films/race-pool.mp4) · [Cat hurdles](demo/films/race-cat.mp4) · [Biped hurdles](demo/films/race-walk.mp4)

**Biped running** &nbsp; [Earth](demo/films/race-earth.mp4) · [Low gravity](demo/films/race-moon.mp4) · [Ice](demo/films/race-ice.mp4) · [Weak leg](demo/films/race-leg.mp4) · [Medley](demo/films/race-mix.mp4)

All eight races use development start 81001. Each 20-second simulation has three independent lanes. Open [WATCH.html](WATCH.html) in a downloaded copy to see all eight.

[One centimetre](demo/films/one-centimetre.mp4) shows what happens when a 41 cm barrier becomes a 42 cm barrier and the athlete gets the same height reading.

| Swimming | Jumping | Contact |
| --- | --- | --- |
| [Three swimmers](demo/films/race-pool.mp4) | [Cat · 12, 26, 40 cm](demo/films/height-gauge-81001.mp4) | [Foot camera](demo/films/photo-review.mp4) |
| [Which point wins?](demo/films/pool-lens.mp4) | [Biped · 12, 26, 40 cm](demo/films/height-shuffled-81001.mp4) | [Collision physics](demo/films/collision-test.mp4) |
| [Interactive race](demo/swim.html) | [Seven high hurdles](demo/films/seven.mp4) | [Jump criteria](extras/METHODS.md) |

In **Which point wins?**, Orange and Blue have the same initial weights and number of updates. At one second, Orange leads by the simulator’s root point. Changing only the scoring point to centre of mass gives Blue a 1.2 cm lead on the very same frame. The film ends with nine saved checkpoints per swimmer. This separate matched pair shares the exhibition start with the three-swimmer race. [How we measured it](extras/design/DISCOUNT.md)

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
```

The main study uses **12.8 s** races. Live uses separate **20 s** development athletes. Durations above 20 s are endurance demonstrations. [Live controls](finals/live/README.md) · [Main reconstruction guide](finals/REPRODUCE.md) · [Specialists](extras/README.md)

## Verify a checkout

```bash
python3 extras/tools/source_edition.py --verify
./finals/run -m unittest discover -s tests -v
./extras/run -m unittest discover -s tests -v
./finals/live/play --mode Biped --seed 81001 --smoke
```

The first command checks file hashes and local links, then exercises both voting routes and the seven field lab players using Node.js. Pass `--media` to decode all films with FFmpeg. Pass `--no-node` for just the file checks. These commands leave the weights alone. The extension includes small read-only regression fixtures under `extras/tests/fixtures`. They are separate from training outputs.

## What is included?

* **[finals](finals/)** contains the original source release, main report and Live roster. Its source manifest still covers the original files.
* **[extras](extras/)** contains the specialist extension. The comparison is in progress. The height sensor, visible distance, physical collisions, rewards and limits are specified in [Methods](extras/METHODS.md).
* **[demo](demo/)** is the compact, self-contained replay selection for this checkout. The full-resolution classroom videos, per-trial evidence and training history are separate local releases. References to generated assets in the underlying research guides refer to those releases.

The main study compares policy-gradient methods including REINFORCE, actor–critic updates and Gaussian PPO. Specialist training uses Gaussian PPO with generalized advantage estimation. MuJoCo, the stadium renderer and scoring are engineering components.

University of Haifa · Reinforcement learning · Team-neutral edition. Developed with substantial ChatGPT and Codex assistance. See [main credits](finals/CREDITS.md) and [extension credits](extras/CREDITS.md) for dependencies, artwork, fonts and licenses.
