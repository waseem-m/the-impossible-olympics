# Race a student in Live Arena

The Academy runs paired training and exams on a specific 24 m course. The [live exhibition](https://github.com/waseem-m/the-impossible-olympics/tree/live-mujoco-arena/extras/arena_runtime) uses the same biped in an open-ended race against the clock, with different starts, a longer time input and optional interventions. It is a separate test of how the athlete behaves. It cannot replace the matched exam.

The classroom choice is student **3301** in all seven timetables, selected before the study outcomes were available. The nine ages match the interactive lesson replay. U000 is the random initial actor. U128 is graduation. The names include the arm and seed. Several early entries really do have identical weights because their practice is identical up to that point.

## The 24 m final and two clocks

Use `./academy/play` from `extras/` in a checkout with both features. This live event has exactly the three-bar Academy task, contact rules and race limit. Choose three different coaches, a training seed and a shared checkpoint. Randomize the start with R or restore the film's start with D. Change the lineup, pause or repeat. Every new race starts at reset with live controller calls. Use the [controls and verification guide](REPRODUCE.md#live-24-m-classroom-final).

The **C** key changes the question. What if the student sees the wrong fraction of time remaining? Watch two copies of one checkpoint with identical physical deadlines. Both use the same 12 s course. The lower lane gets a signal scaled for 20 s. Compare the last foot across the bar.

[![At 3.070 s one trailing foot is still airborne and the other touches the first bar.](classroom/Clock.jpg)](films/The_Second_Clock.mp4)

[View the clip](films/The_Second_Clock.mp4) · [Read the 2,688 paired results](CLOCK_RESULTS.md) · [Verify the recorded setup](evidence/final-x11.json)

## Lesson replay and the open Arena

![The recorded replay with training sliders, a shared track and four classroom shortcuts](classroom/Replay.jpg)

For a quick offline comparison, download [Academy.html](classroom/Academy.html) and open the local file in a browser. Each of the 441 trials is recorded on the same exam start, **333001**. Pick one of the seven tasks and set the two coloured sliders independently. The horizontal strips show lesson order. Graduation at the same budget can hide a completely different training history.

| Key | Comparison | What to watch |
|---|---|---|
| 1 | Academy, first practice vs graduation | Can an eight-second sprint stay upright? |
| 2 | Academy, after balance vs graduation | A student can fail by walking away while staying upright. |
| 3 | Academy vs No vertical at unit 52 | Watch the back foot as the torso crosses each stripe. |
| 4 | Academy vs Refreshers at graduation | Both must settle after the same push. |

Press Space to play and the arrow keys to step when the focus is outside a form control. The player shows actual samples every 20 ms and the exact terminal pose. It freezes a stopped student. Scoring checks every 2 ms. All 63 exported policies reproduced their seven recordings, including the packed poses. These classroom entries contain 54 distinct sets of mean weights.

To set up a new contest from a combined checkout, start [Live Arena](https://github.com/waseem-m/the-impossible-olympics/pull/8) and press **Q**, then **5**, **6** or **7**. The corresponding terminal commands below run from `extras/`. The three presets share development start 45330110 and a 20 s clock. The class can edit any setting, intervene and request the same-start comparison at the bell.

```bash
./arena_runtime/play --ticket academy/tickets/ages.json
./arena_runtime/play --ticket academy/tickets/rematch.json
./arena_runtime/play --ticket academy/tickets/remix.json
```

`ages` puts three points in the same training history on a flat track. `rematch` races the graduates of Direct, Progressive and Academy. `remix` gives Academy, Mixed and Refreshers the same course. Ask the class whether their choices change when the sequence of lessons changes but the counts stay fixed. The Arena includes 105 other selectable entries. Its registry matched the original Academy sensors and actions at 630 live ticks and 630 additional sensor tests, including boundaries. That validates the transfer of the controllers into the player. A different task clock, course or observation history can still change their actions.

With multiple graduates installed, the arrows on the Challenges screen change the training seed. This leaves the starting pose and course alone. A card stays disabled if its required checkpoints are missing. Press R back at the starting line if you would also like to change the race start.

<details>
<summary>Reveal the three live rehearsals without audience intervention</summary>

All three used the ticket settings fixed before graduation. These are individual examples outside the 24 m exam.

| Ticket | What the audience will see on a clean launch |
|---|---|
| [Ages](tickets/receipts/ages.json) | After balance the athlete stays up and moves 0.024 m. After running it travels 12.29 m before falling. The graduate stays up for 20 s and covers 53.87 m. Ask which student would pass a station test. |
| [Rematch](tickets/receipts/rematch.json) | Each earns one legal jump. Progressive earns it at the second bar after missing the first. All three fall by 7 s. No winner. |
| [Remix](tickets/receipts/remix.json) | The last fall at 6.464 s stops the display clock at 6.48 s. No winner. The Academy graduate has exactly the same state, action and geometry hashes in lane one as it had in lane three of Rematch. |

The files record inputs, hashes and decisions from the judge. Use `--verify` to recompute a race and check it against its saved receipt. Use `--receipt` to open the review on screen.

```bash
for name in ages rematch remix; do
  ./arena_runtime/play --verify "academy/tickets/receipts/$name.json"
done
```
</details>

## The lane swap

[Watch all three challenges](films/The_Lane_Swap.mp4) · [Review timing and trace hashes](films/The_Lane_Swap.json) · [Inspect the renderer](lane_swap.py)

This short recorded exhibition follows all three setups, including both heats without a winner. The setups were fixed before graduation. We chose the story and the final close-up after seeing the receipts. All three races rerun the trained policies and the simulator from their original settings. The director holds the starting poses for the vote, plays the races at normal speed, freezes stopped runners and replays 4.700–6.464 s of the last two races at one fifth speed. No synthetic pose is added.

**Why the last two runs agree.** The Academy graduate moves from lane three to lane one. Other runners have different policies. They cannot perturb its body, and their states never enter its observations. Its own course, start, clock and controller are identical. The two independent integrations match on all 808 actions and 3,233 body poses, including the initial pose. The result confirms lane independence on this case. It offers no evidence about how a controller would respond to an opponent it could actually sense.

The recorded bar-two contact carries interval index 2,604. That interval starts at 5.208 s. The solver report is available at 5.210 s and the display waits for it. The 4 ms replay sampling shows the hit on its first frame at or after the report. The common 6.464 s stop is a control boundary. The class sees different heat end times because the rest of each field is different.

## Export and check policies

Run these commands from `extras/` with the project environment enabled. Creating an export needs the completed local training folders. Verifying it does not.

```bash
./run -m academy.export results/academy/library --seeds 3301
./run -m academy.export results/academy/library --verify
```

The publication contains only the three linear layers of each Gaussian mean policy. Sampling variance, critic weights, optimizer state and training traces never enter a live decision. Files contain ordinary float32 arrays. Each manifest links the source checkpoint digest, mean parameter digest, number of simulator decisions and archive digest. A fresh export checks architecture, training source hashes, full exposure, timetables and exact action equality on a fixed set of numerical probes before publication.

The optional **graduates** folder adds units 64 and 128 of the other 15 seeds, across all seven coaches. Together with the 63 classroom actors it provides every primary halfway and graduation policy. This lets a reviewer reproduce the whole 96-start final comparison from the repository. To export that selection from the training archive, run `./run -m academy.export results/academy/graduates --seeds $(seq 3302 3316) --units 64 128`. In a combined checkout load it with `./arena_runtime/play --library academy/graduates`. A larger local export with every saved checkpoint includes this group already. Avoid combining the two optional exports with each other.

When the two features are in one checkout, a library under `extras/academy/athletes/` is detected automatically. For a private selection export other seeds, times or arms to an additional directory. The example below includes every recorded time available for the selected schedules. It excludes the classroom entries to avoid name collisions.

```bash
./run -m academy.export results/academy/more --seeds 3301 3302 --arms direct academy --all-marks --omit-public
./arena_runtime/play --library results/academy/more
./run -m academy.bridge academy/athletes --deployed-only
```

For separate checkouts run the cross-check from the live branch's `extras/` using absolute paths to the other branch's `academy/bridge.py` and library. Run `./run /path/to/academy/bridge.py /path/to/library --deployed-only`. Omit the last flag to compare against the full source checkpoints. The script checks the 64-dimensional forward observation at actual simulator states, at either side of the range cutoff and near bin edges. It also checks motor commands against the original actor where available and repeats a mixed-physics hurdle exhibition from reset. Its synthetic sensor cases never contribute to a race.

The Arena always issues the forward command to an Academy entrant. Locomotion, contact and the short-horizon command tests in the Academy report are scored by the original [examiner](exam.py). The Arena's own competition rules apply to live races. The class can ask a new question, for example whether the same graduate copes with an unexpected ice patch, without changing the primary result.

## Classroom checks across cohorts

[Shared library](evidence/rehearse-public.json) · [Complete local library](evidence/rehearse-full.json) · [Live policy checks](evidence/all-bridge.json) · [Clock measurements](evidence/arena-light.jsonl)

The [rehearsal](rehearse.py) uses the real Q menu and keyboard controls. It checks that missing ages stay disabled, runs MuJoCo, repeats the entire race from its receipt, and checks the graduate lane across the two hurdle fields for each training seed. All 33 available races with the compact graduates matched the same movements and outcomes in the larger library. The complete library adds 15 early-age races. Archive identifiers differ when files are repacked. We checked motion digests directly.

| Installation | Selectable entries including other sports | Academy challenges |
|---|---:|---:|
| Classroom | 168 | 3 |
| Classroom and graduates | 378 | 33 |
| Classroom and all other local ages | 3,417 | 48 |

The last version offers 3,312 Academy entries. Several students legitimately share early weights. The additional 3,249 entries matched the original controllers on a live observation each and on 32,490 sensor boundary checks. The attached diagnostic loaded those entries with the base 105 in isolation. The full player also loads the 63 classroom entries.

Both hurdle fields gave no legal winner on the single shared start for all 16 training seeds. Every lane fell. The same Academy graduate has the same pose history in both fields for each seed. Do not count those duplicates as extra evidence. Use **Q → 5** to illustrate training on a flat track. Use **Q → 6** to ask where the transfer breaks down. The [clock check](CLOCK.md) addresses one possible difference between the short exam and this longer exhibition.

The in-memory SDL test without competing training jobs displayed 3,600 of 3,600 ticks across Earth, hurdles, pool and a mixed heat. Each of the first three ran for 20 simulated seconds. The mixed heat stopped at 12 seconds after all lanes fell. The largest difference between simulation and wall time was 0.019 s or less. These figures exclude menu loading. A physical projector, desktop compositor and input handling can introduce additional delays. See [live checks under training load](https://github.com/waseem-m/the-impossible-olympics/blob/2b7a4c72bb99de0d8845d448b88c4ac64654946e/extras/arena_runtime/CHECKS.md).

From a combined checkout, run `./live/run -m academy.rehearse ../academy/evidence/rehearse-public.json --verify` from `extras/`. For all saved ages export the optional library first, then supply `--extra` with its absolute path and verify the corresponding full receipt table. For separate checkouts, run the live branch's `./live/run` with this branch's absolute path to `rehearse.py`.

### Desktop rehearsal on 21 December

We launched both applications in an isolated 1366 × 768 X11 session with Metacity and software SDL. The Academy test used real keyboard and mouse events to change a lineup, switch to the paired final, enter full screen, start, pause, continue and step the slow replay from 0.158 s to 0.160 s. Both lane records matched the film exactly. A bare X server without a window manager failed to resize the full-screen window. The same test in windowed mode on that server passed with a byte-identical receipt. A physical projector still needs rehearsal.

In a separate live hurdle test, the G key requested 25% gravity at 5.12 s, applied at 5.20 s. Restoring the normal schedule was requested at 10.96 s and applied at 11.00 s. The comparison replay opened after the finish. These timings depend on when the keys reach the player. The resulting [crowd receipt](evidence/crowd-x11.json) differs from the scripted demonstration. Repeating both races from reset verified their recorded commands, motion and scores.

```bash
./academy/play --verify academy/evidence/final-x11.json
./arena_runtime/play --verify academy/evidence/crowd-x11.json
```
