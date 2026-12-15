# Live Arena

[Watch the 53-second demonstration](films/The_Crowd_Experiment.mp4) · [Open the hurdle setup](examples/photo-lab.json) · [Review checks and timing](CHECKS.md)

Hand the audience the controls. Pick one to three checkpoints, make a course and ask for a prediction. At the gun, the selected policies see their own bodies and control real MuJoCo instances on a shared clock. A saved movie is never an input to a new race. The [original recorded Arena](https://github.com/waseem-m/the-impossible-olympics/pull/6) remains a separate browser fallback.

All races here are **development exhibitions**. A memorable finish does not estimate a training effect.

![Three lanes, two mechanical cats and a biped in the live setup editor](checks/Starting_line.jpg)

## Projector check

Use the Linux project environment with Python 3.12, the [pinned dependencies](../requirements.txt), the vendored modules supplied in this checkout and the SDL2 shared library. Run from the repository root. The launcher resolves paths before changing directory. Use `OLYMPICS_PYTHON` for a nonstandard interpreter.

```bash
extras/arena_runtime/play
extras/arena_runtime/play --fullscreen --ticket extras/arena_runtime/examples/photo-lab.json
extras/arena_runtime/play --list
```

No web server, network connection, CUDA device, new training or ffmpeg installation is needed for the player. A fresh race defaults to a newly sampled development key. It never opens the original evaluation bank. Rehearse at the projector's resolution before class. The interface is drawn at 1920 × 1080 and letterboxed by SDL. Focus loss pauses the race. F11 toggles fullscreen except while typing a search. Escape backs out of an editor or pauses play. From the home screen it exits.

### Pick a challenge

On the starting screen, press **Q** or choose **Challenges**. The first four cards open a hurdle experiment, three generations of a runner, a reversing current and a race with two surprises. Each card sets up a new simulation. The student on stage can change everything before pressing Space. Escape cancels the selection.

![The seven challenge cards with Academy students installed](checks/Challenges.jpg)

An installed [Academy library](https://github.com/waseem-m/the-impossible-olympics/tree/olympic-academy/extras/academy) adds up to three more cards. Press a number or click a card. These are the same tickets and initial pose as the classroom examples at training seed 3301.

| Keys starting at home | The experiment |
|---|---|
| **Q → 5** | Give the same biped a 20 s sprint after balance, after running and at graduation. |
| **Q → 6** | Race Direct, Progressive and Academy over seven solid bars. |
| **Q → 7** | Change the order of practice while holding each lesson's total decisions fixed. Compare Academy, Mixed and Refreshers. |

With multiple students installed, the arrows in Challenges change the training seed for the three Academy cards. Each uses the same development start, 45330110. **R** at the starting line changes the race start independently. The menu disables a card when some ages are missing for that seed. Every compatible entry is also available from the normal lane picker. In the base installation the four Arena cards fill the screen.

### A one-minute challenge

1. Press **Q → 1** for the [hurdle setup](examples/photo-lab.json). The class picks a lane. Try **Gauge** in lane two.
2. Press Space. At about five seconds tap **Moon** or G. At about ten seconds tap **Schedule** or 0. Let the audience choose when. The physics indicator shows what actually reached the runner.
3. At the bell choose **Without crowd?**. The same initial states and controllers run again with the scheduled changes alone. Choose any lane or press 1–3. Step through the first miss. Ask whether a temporary lead meant the athlete would finish legally.
4. Change the start number before generalizing. Use **Live rematch** for the same initial conditions with a fresh chance to intervene.

To see the exact illustrated example, open the saved receipt. The simulator checks the commands, poses, contacts and score before showing the result. The JSON file alone is sufficient.

```bash
extras/arena_runtime/play --receipt extras/arena_runtime/films/The_Crowd_Experiment.json
extras/arena_runtime/play --verify extras/arena_runtime/films/The_Crowd_Experiment.json
```

In this scripted example, key 45017600, the two requests at 4.94 and 9.94 seconds applied at 5.00 and 10.00. All first 501 cat poses and 2,501 biped poses matched in the paired comparison. Gauge was over a metre ahead of its scheduled twin before hitting the third bar at 7.88 s. It managed two legal jumps and 36.565 m. The scheduled twin cleared seven and travelled 80.869 m. No athlete won the crowd race. This example used the same field and key as the interface preview. The announcement times were chosen to illustrate the decision boundary. No start was replaced after the intervention. The film replays the collision at half speed using genuine intermediate 10 ms poses.

## Design a new event

| Control | Effect |
|---|---|
| Event tabs or left/right | Earth Dash, Moon Bounce, Butter Track, Sleepy Leg, Medley, Hurdles or Freestyle. The suggested field follows the event until manually replaced. |
| Athlete card | Filter and type to find any compatible policy. Remove a lane, add one back, or select the same athlete twice. The icons are generic body illustrations from a separate 0.4 s simulation. |
| Clock and start | Choose 20, 40, 60, 80 or 100 s. R randomizes the pose and seeded track. E accepts a number from 0 to 99999999. S on the home screen surprises the class with a random field and event. |
| Physics | Set the opening conditions. A preset event changes only its named parameter and returns to the opening settings. |
| Schedule | Select a cue, edit its time and levels, insert or remove changes. Each custom cue specifies a complete world and the custom sequence supersedes the preset. Changes align on 0.2 s boundaries. A shorter clock drops out-of-range cues with a notice. |
| Hurdles | Add solid bars to any ground event. Choose a height band or edit each height from 5 to 55 cm. Change first position and spacing. The seven hand-set heights repeat on extended tracks. |
| Vote | Choose a favourite without affecting any controller or score. |
| History | Select a local receipt to repeat the entire race from reset. History never supplies motions for a new simulation. |

Try [three stages of one runner](examples/learning.json), [a moving current](examples/tidal-pool.json) or [a mixed field under several changes](examples/relay-on-ice.json). New JSON tickets use the same fields and bounds as [the editor](settings.py). Times are milliseconds. Each field may be omitted to use its default. An empty plan requests the event preset. An Earth or pool ticket with an empty plan has constant opening conditions until a spectator intervenes.

### In the stadium

* **Space** pauses or resumes. The right arrow advances 20 ms while paused. **S** toggles quarter speed. Select a lane strip or press 1–3 to magnify a measured pose. The main camera opens at 40 m, starting line at 17.5%, follows the lead from about 25 m and widens for the active field. At extreme separation use the detail view. A fallen athlete stays where it fell and can leave the shot.
* **G, I, D** select low gravity, slippery ground or reduced drive. **A, B** apply a horizontal torso force of −150 or +150 N for 0.20 s. Pool keys **G, I, D, A** select thin fluid, viscous fluid, opposing or following flow. For any event **P** pauses to combine custom values. The quick presets replace the complete world. Pushes leave the selected world intact. Repeating a push restarts its timer at the next common decision boundary.
* **0** releases the override and returns to the scheduled world at that instant. A manual world persists through future scheduled changes until released. During an override the forward schedule warning is suspended. A last-moment request cannot reach an already completed action.
* Click **Leave** and confirm to abandon an unfinished race. No score is issued. Completed race receipts are written under `extras/results/arena_runtime/receipts/` or the chosen `--folder`. Save failures are reported on screen. Reviewing, stepping or seeking changes only the presentation clock.
* At results use **Space** for the full replay, **S** for the finish, **R** for a fresh live rematch or **C** for the schedule-only comparison when a manual request was applied. Each lane's review starts near a contact, the first crossing or its last active moment. The controls and the timed replay are silent. The example film has a separate stadium soundtrack.

## Physics and scoring

The original Gaussian policies run in deterministic evaluation mode. Fixed checkpoints never learn in the player. The three body families use their own native observations and decision periods. Cat decisions last 50 ms with five 10 ms substeps. Biped decisions last 8 ms with four 2 ms substeps. Swimmers use four 10 ms substeps per decision. The UI presents 20 ms ticks. A lane may integrate the rest of its current command but never crosses a common intervention boundary early. A request takes effect at the first shared boundary at or after the displayed tick. The interval is the least common multiple of the participating action periods and the 20 ms clock, at most 200 ms. The receipt distinguishes requested and effective times. If all athletes fall before a pending request is delivered, it remains unapplied.

| World control | Allowed values | Physical effect |
|---|---|---|
| Gravity | 15–160% | Scale the vertical gravitational field |
| Friction | 5–200% | Scale sliding friction on every collision geometry |
| Leg drive | 5–100% | Scale the rear three cat commands or the biped's left three commands |
| Density and viscosity | 40–180% and 20–300% | Scale the swimmer model's native fluid parameters |
| Current | −1.50 to +1.50 m/s | Change the horizontal background fluid velocity |

Physics applies identically in all active lanes, with independent contacts and randomized bodies. A key gives repeatable body-specific initialization. Different morphologies cannot share the same joint state. Sensors differ by training. The indicator for combined worlds shows each active gauge. Artwork prioritizes drive, then friction, then gravity. A single-category warning uses that priority. The audience can create out-of-training conditions, simultaneous changes, unfamiliar jumps and long horizons. An agent may be unaware of obstacles. None of these changes establishes a new official benchmark.

Rank by forward displacement at the bell rounded to the nearest millimetre. A tie shares gold. The swimmer's centre of mass is the gold cross. Swimmer lanes are top-down with a lateral camera following each centre. Forward displacement and shape are to scale. A biped fall ends its race. Cats can tumble without terminating. No legal finisher means no winner. The hurdle judge requires every bar, no contact, whole-body clearance with 80 ms flight, passage and a stable landing. A live hit marker reports a solver contact. The final [judge](../measure.py) also checks poses between decisions. A displayed speed averages the last 0.4 s or the elapsed portion at the start. A stopped lane's displacement stays fixed.

The paired review recomputes the course from reset with no manual commands. It compares every recorded joint position through the first delivered change and the initial velocities, controller identity and course. It preserves scheduled changes and their warnings. Later differences include closed-loop feedback, changed warnings, contacts and falls. The comparison estimates the effect of the whole intervention history for that starting state. It cannot separate the contribution of individual interventions or establish a population effect.

## Checkpoints and reproducibility

The base catalog has 105 choices with 98 distinct checkpoint file digests. This includes the trained 20 s roster, the specialist entrants, earlier checkpoints, the shared and paired leg experiments, the swimming policies and the 80 m study. Historical 12.8 s policies are labelled and run with a normalized clock. Some choices reuse the same weights. The catalog is explicit so private run archives are never searched. The Academy classroom export is optional. If `extras/academy/athletes/manifest.json` exists, it adds hash-checked deterministic actors automatically. A biped from the 12 s Academy race is being tested on a different clock here.

To include an additional trusted checkpoint, create a new folder with its local file and a `manifest.json` like this, replacing the placeholder with its actual digest. You can supply `--library` several times to combine folders with distinct entries. Repeating a folder loads it once. For example, add the Academy's public selection and then a private export made with `--all-marks --omit-public`.

```json
{"version":"arena-1","entries":[
  {"name":"My runner 128","group":"My runner","age":"Round 128",
   "like":"Stride","file":"128.pt","sha256":"REPLACE_WITH_LOWERCASE_SHA256"}
]}
```

Launch with `extras/arena_runtime/play --library PATH_TO_FOLDER`. Choose a **like** entry that has exactly the same input features, normalization, neural network, action order and decision period. The loader checks file hashes and expected output limits. It cannot guarantee semantic compatibility from tensor dimensions alone. Do not use unknown files. An Academy export instead uses `like` equal to `academy`, a named section of a non-pickled NPZ file and the six tensors in [registry.py](registry.py). Use distinct names in separate libraries.

### Verification commands

From `extras/` with the project environment selected, these checks use only development starts. Choose new output paths for each timing or movie run. The demonstration and media verifier need ffmpeg and ffprobe.

```bash
SDL_VIDEODRIVER=dummy SDL_RENDER_DRIVER=software ./live/run -m unittest -v arena_runtime.test_race arena_runtime.test_desk arena_runtime.test_projection
./run -m arena_runtime.verify
./live/run -m arena_runtime.classroom ../results/arena_runtime/preview --preview
./live/run -m arena_runtime.classroom ../results/arena_runtime/film
./run -m arena_runtime.verify --master results/arena_runtime/film
SDL_VIDEODRIVER=dummy SDL_RENDER_DRIVER=software ./live/run -m arena_runtime.timing ../results/arena_runtime/speed.json
SDL_VIDEODRIVER=dummy SDL_RENDER_DRIVER=software ./live/run -m arena_runtime.pace ../results/arena_runtime/clock.jsonl
```

The first command plays actual test races through the controller, renderer and controls. The second verifies the small film digest and reintegrates both runs. The timing test measures unpaced throughput. The clock test calls the same loop as the live player. It counts unique presented ticks, measures time to the bell and verifies the resulting receipt against independent replay. For the earlier recorded Arena's manifest, run `./run -m arena_runtime.parity PATH_TO_RACES_JSON --workers 3`. All 176 lanes matched in the cross-check. Neither the recorded manifest nor diagnostic films are needed for live racing.

The display draws into one full-resolution [SDL2 streaming texture](https://wiki.libsdl.org/SDL2/SDL_LockTexture) per frame. The test [reads the displayed pixels](https://wiki.libsdl.org/SDL2/SDL_RenderReadPixels) on the in-memory driver and checks that the faster upload and the original presentation path agree in both windowed and full-screen modes.

The live loop advances every simulation decision even when a display tick is missed. A large operating-system stall is limited to 250 ms of catch-up per UI iteration. A focus loss pauses play. Final hurdle scoring, rechecking a receipt and computing the twin may pause briefly after a race. Receipt matching is strict about numerical results, software versions and controller hashes. Reuse the same CPU stack to check a saved race. The graphical system is presentation infrastructure. This milestone changes no learning algorithm, reward, frozen policy or experiment.
