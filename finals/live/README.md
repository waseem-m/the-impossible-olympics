# The Impossible Olympics Live

An optional Linux desktop simulator for open questions after the talk. The [classroom show](../classroom/index.html) has its own offline films and two audience-selected endings. Its controlled study lasts 12.8 seconds. Live starts with **20-second development athletes**, trained with a real 20-second deadline. None of its points enter the study.

Use the extracted research package and follow the [installation steps](../REPRODUCE.md). From the project root in a graphical session with SDL2 available, try

```bash
./live/play --mode Biped --duration 20 --seed 82011
./live/play --mode "Crowd control" --seed 81001 --fullscreen
./live/play --mode Relay --duration 40 --seed 81001
./live/play --mode Qualifier
```

Use one command at a time. If an extractor lost the executable bit, use `bash live/play`. The research package includes `live/roster`. The launcher verifies all six final weight files before opening the window. A bare source checkout with no exports prints a warning and uses earlier development athletes. A partial export stops the launcher.

## A three-minute lab

1. **Watch a real gait.** Start Biped. Orange was rewarded heavily for staying upright. Cyan is an earlier alternator. Purple is the selected gait. Follow the loaded foot and the counter, then press R to replay. A fall stops that lane. Reaching the horn by hopping is possible. Press V at the start or end to compare three snapshots of the selected training path.
2. **Try one policy twice.** At the Biped start press L for Shared Legs. Each copy has the same network and a different local view. Press P to see the frozen partner experiment. Orange runs the shared policy. Cyan and purple freeze that right leg and train the left, starting with different amounts of action noise. Press V to compare selected with last updates. These historical baselines have different training budgets.
3. **Let the room change the rules.** Open Relay. Watch the translucent copies keep their original controllers. K exchanges Atlas and Jolt while the physical bodies continue uninterrupted. Press 2 for ice, then 0 for Earth. Both real and ghost lanes face the same physics. This interactive demonstration differs from the eight-branch study in the report.

## Controls

| Keys | Effect |
|---|---|
| Space | Start, skip countdown, pause, resume or advance after the horn |
| Left / Right | Choose a tab before or after the race |
| [ / ] | Cycle through 20, 40, 60, 80 and 100 s at the start or finish |
| S, digits, Space | Set a start number outside the fixed Cup |
| N / R | Next heat or fresh start / replay the last result at the horn |
| 0 / 1 / 2 / 3 | Earth, Moon, Butter or Sleepy in interactive cat modes |
| − / + / A | Change active strength by five percentage points / release the physics override |
| J / K / L | In Relay, swap lanes 1–2, 2–3 or 1–3. A manual exchange cancels future automatic exchanges. |
| G | Toggle the unchanged controllers in Relay |
| T / . | Half speed / single decision while paused |
| V / L / P | Alternate pilot view / shared legs / fixed right leg, where available |
| D | Advance to the board if all walkers have already fallen |
| F / H / Esc / Q | Fullscreen / help / abandon heat or quit at start / quit |

Shuffle generates a secret physics schedule. Crowd control starts on Earth. Hurdles adds physical obstacles that the athletes cannot sense in advance. Swimmer compares learning with centre-of-mass and root-position rewards. The Qualifier tab starts a five-event sequence on the earlier exhibition starts. The Cup alone awards points. A tie to the nearest centimetre divides the points for the occupied places. Each duration has its own standings.

## What a longer run means

The cat at 20 s makes 400 decisions and the walker makes 2,500. Every longer demonstration is a continuous simulation with a clock rescaled to the selected deadline. The controls may differ from the very first second. There is no mid-race reset, splicing or extra training. The [length experiment](../design/LENGTHS.md) checks this behaviour. A 100-second run is an extrapolation. For the earlier 12.8-second **exhibition**, launch with `--duration 12.8`. That legacy switch loads older exhibition policies. Use the [classroom race](../classroom/index.html) for the final study.

## Verify a race

The [Live gallery](../generated/display/20-81001/index.html) contains all 13 modes from the headless test. Try `./live/play --replay "$PWD/generated/display/20-81001/Relay/race.json"` from the project root. That run has a manual controller exchange and lunar gravity from decision 25. The separate [Cup](../generated/showreel/live-cup.mp4) and [leg tests](../generated/showreel/live-legs.mp4) in Classroom use the same activities. They hold the scientific study and the exhibition apart.

A new heat writes JSON under `live/logs/`. R replays it without awarding more points. To replay later, pass an absolute filename to `./live/play --replay`. A recording includes its version, model fingerprints, decision-by-decision script, audience inputs and state/action digests. Playback reconstructs the script from the inputs and runs the simulation again. Keep earlier recordings with their own original app. Different runtime builds can change floating-point trajectories.

For a noninteractive check, run `./live/play --duration 20 --smoke`. In a fresh working copy, add `--seed 81001 --proof` to save frames and replay inputs to `generated/display/20-81001`. The launcher refuses to overwrite an existing display proof. This uses SDL's dummy driver to exercise 13 events, controls, finishes and replay. `./live/run benchmark.py` measures the simulation and drawing loop on the same dummy display. Neither measures the classroom projector or its refresh rate.

## Display performance

A 20 s Relay with three unchanged controllers in parallel completed all 400 decisions in 20.06 s on this machine. It averaged [57.1 fps at 1920 × 1080](../generated/display/20-81001/benchmark.json), with 16.7 ms median work and 19.5 ms at the 95th percentile. The display uses up to four OpenCV threads for drawing. The [earlier single-thread run](../generated/display/20-81001/benchmark-serial.json) averaged 45.9 fps. These are two timing samples. The last input landed one decision apart. With fixed inputs the new display path reproduced all 43 diagnostic images and 13 replay logs byte for byte. Training and the offline movie renderer keep their own thread settings.
