# The Impossible Olympics • Specialist stadium

Use [the programme](../START_HERE.html) for the offline films and [the height test](../height.html) to scrub recorded, synchronized jumps. This simulator runs the trained policies against real collidable boxes, gravity changes, friction changes and weak drive. The earlier seven-feature Live release remains in the parent project. Use the `play` launcher **one directory above this file** for the new events.

## Show a jump

In a Linux graphical session, start in the extension root. See [the environment notes](../REPRODUCE.md).

```bash
./play --event cat --lab 1 --middle-cm 26 --seed 91010
./play --event walk --height varied --lab 1 --bar 1
./play --event walk --height high
./play --event pool
./play --event mix --fullscreen
```

The two laboratory commands repeat a single frozen specialist in three independent lanes. Every lane receives the same initial state, on the same clock. A choice of bar affects that bar only. No runner knows its height until the first sensor reading within 3.6 m. The default 81001 is the development start for full race films. Other highlighted numbers are selected teaching examples.

| Press V | Top | Middle | Bottom |
|---|---|---|---|
| First time | Actual and reported 12 cm | Chosen height, correct | Actual and reported 40 cm |
| Again | Actual 12, reported 40 cm | Chosen height, correct | Actual 40, reported 12 cm |
| Again | Actual 40, reported 12 cm | Actual 40, reported choice | Actual 40, reported 40 cm |
| Again | Return to competition | Return to competition | Return to competition |

Try the first and third settings. First ask whether the three jumps look different. Then ask whether telling the truth actually helps on the high bar. The athletes can fall before they reach a selected later bar.

## Let the room set the heights

Press **C** before a hurdle race. Click within a column to set its physical height or use the arrow keys. Keys 1 to 7 choose a bar. L, M and H set 12, 26 and 40 cm. R gives a staircase pattern with a low fourth hurdle after the first 40 cm obstacle. Apply the course with Enter and start the race with Space. Changes cannot affect an ongoing simulation. The editor returns to competition mode when you apply it.

```bash
./play --event cat --bars-cm 12 26 40 12 40 26 40 --seed 81001
./play --event walk --bars-cm 12 26 40 12 40 26 40 --seed 81001
```

A custom course retains the positions for that start. All three lanes get the same seven heights. Moving directly between the cat and biped races preserves the pattern. H restores the generated heights. Longer exhibitions repeat the seven values. In the height lab the chosen test bar overrides just that entry. Replays retain the original layout. These audience races do not enter the reported comparisons.

### Move the first hurdle

Before a hurdle race or height test, press **X** to move bar 1 to 8 m, then another half metre with each press up to 12 m. One more press restores the original position. **Backspace** restores it immediately. Every other obstacle, all heights and the starting pose stay the same. Moving from cat to biped keeps the setting. Leaving the hurdle events clears it. The replay verifies the new physical position.

```bash
./play --event walk --lab 1 --first-m 8 --seed 81001
./play --event walk --lab 1 --first-m 10.5 --seed 81001
```

The half-metre positions are development diagnostics. The scored competition uses its original integer spacings. For learning checkpoints use the [training room](../progress.html).

## Eight events

Use `cat` or `walk` for hurdles. The high course draws 30–42 cm barriers. Other height options are `varied` at 10–42 cm, `low` at 5–12 cm, `middle` at 18–30 cm and `tower` at 45–55 cm. Final results rank verified jumps, then clean passages, survival and distance in that order. The cat has no fall termination. Whole-body passage alone does not verify a jump. See [how we scored it](../METHODS.md).

The event `pool` scores actual whole-body travel, even for the policy rewarded for moving the origin of the torso frame. For biped running, `earth` stays constant and `moon`, `ice` and `leg` change the world from 5 to 12 s in a standard 20 s race. The event `mix` uses four 5 s legs. Finishing comes first, followed by distance. Screen distances resolve to centimetres and ties can share the lead.

## Keys

| Controls | What happens |
|---|---|
| Space or Enter | Start, skip countdown, pause or resume |
| Left or Right | Choose another event before or after racing |
| N or S | Advance one start or type a start number, then Enter |
| H | Restore the generated course or cycle the presets |
| C | Design a course with seven solid bars |
| V, then B | Cycle the tests and select a hurdle from 1–7 |
| X or Backspace | Move bar 1 through 8–12 m in half-metre steps, or restore its original placement |
| Up or Down | Adjust the middle height by 1 cm, from 5 to 55 cm |
| Z, T, period | Select the magnifying lens, toggle quarter speed or advance 20 ms while paused |
| J or K | Review a hurdle after a race or in a verified replay |
| R or D | Replay a result or complete the clock once all bipeds have fallen |
| 0, 1, 2 or 3 | During a biped running event choose Earth, 25% gravity, 5% friction or 35% left drive |
| A | Return a manual override to the scheduled world |
| [ or ] | Choose a 20, 40, 60, 80 or 100 s show |
| F, Esc, Q | Fullscreen, back to start, quit |
| ? or / | Help |

Only the 20-second event is a research comparison here. Longer shows extrapolate the countdown, schedule and obstacle count. A manually triggered change has no advance warning. The blue and orange copies in the offline two-lane viewer have separate roles from the three lanes here.

Finished live recordings are stored under `logs/live`. To replay, use `./play --replay logs/live/FILE.json`. The replay uses the original policy digests and intervention timeline. It verifies per-decision states and scores. It never modifies a training checkpoint.

