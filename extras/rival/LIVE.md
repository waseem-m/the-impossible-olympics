# Beat the Rival

**Take one decision away from the computer.** You have 9 seconds to call the start of a warning. A trained PPO opponent watches the same opening strides and can make its own call. You each control one simulated lane. Your goal is to hold the athlete to **fewer metres**. Only the timing changes. Both runners have the same body, starting state, skills and chance to react.

[The game before you commit](checks/Stride.jpg) · [Both lanes](checks/Two_calls.jpg) · [Scoreboard](checks/Result.jpg) · [Offline alternative](booth/Timing_Challenge.html) · [Scientific protocol](PROTOCOL.md)

![A live stride and the call button](checks/Stride.jpg)

## Try it

From the repository root use the [Live Arena prerequisites](../arena_runtime/README.md) and the pinned project environment. Use `OLYMPICS_PYTHON` if your Python installation is outside the checkout. No network, GPU or training archive is needed. Render the desktop window with SDL2. **F** or **F11** toggles full screen.

```bash
extras/rival/play
extras/rival/play --runner all --seed 7112 --key 374015 --fullscreen
```

1. **C** chooses Relay, the specialist, or Switch, the generalist. The arrow keys change the PPO rival. **R** draws a different classroom reset. **D** restores the first one. Starts are restricted to 374014–374999, disjoint from the research and illustration blocks.
2. **Space** starts the countdown. Once racing begins, watch the athlete or the magnified stride. The readouts give torso height and recent horizontal displacement per second over at most the last 100 ms. The game hides the rival's entire lane, including any effect on your camera, until your decision is final.
3. **Space** or the yellow button takes the first unused call time at or after the input is processed. The 21 options are spaced 0.4 s apart from 1 to 9 s. If you wait, the deadline announces automatically if the runner is still in play. A warning lasts two seconds. Then the left leg receives 35% drive for seven seconds. Both races last at most 20 s. Falling freezes that lane's distance. The winner uses the full precision of the two distances.
4. **P** pauses or resumes. **Esc** returns to setup and exits from there. At the result, **R** retries the same game, **C** returns to setup, **Space** replays and **S** starts a quarter-speed replay. The arrow keys step through replay in 2 ms increments. Both timelines are visible in replay.

**For the presenter.** Let the audience shout “now” and designate one person to press the button. Ask if their timing will also work on Switch. Retrying the same setup gives the human knowledge of a previous outcome. Never combine these games with evidence about an unseen opponent.

## Check a race

Each runner chooses six motor commands at 125 Hz. MuJoCo advances four 2 ms samples per command. At an available announcement time the PPO rival reads the live unannounced state. Its only actions are wait and announce. The program never reads future observations to choose, and never uses a stored payoff to advance the runner. Replays show the actual sampled poses. The [separate offline booth](booth/Timing_Challenge.html) deliberately uses previously simulated branches. Download it and open it locally.

Every score writes a JSON receipt under `extras/results/rival/live` or the directory given to `--folder`. It records the button boundary, announcement, inputs to the rival, controls, actuator and pose digests, frozen policy identities and outcome. Use `--verify` to play again from the reset with both policies. It rejects altered commands, moments, poses and scores.

```bash
extras/rival/play --verify path/to/duel-RECEIPT.json
cd extras
./live/run -m unittest rival.test_duel rival.test_game rival.test_archive
SDL_VIDEODRIVER=dummy SDL_RENDER_DRIVER=software ./live/run -m rival.rehearsal ../results/rival/new-rehearsal
```

The independent tests include an opponent choosing immediately versus one always waiting. Even with divergent poses the pre-commit pixels had to match. A separate check compares every 2 ms pose with the independent fixed-action simulation, plus the announcement and final score with the uninterrupted rival implementation. The rehearsal exercises the SDL input and presentation loop with a scripted press and validates the final receipt. Use a fresh output directory.

## Classroom timing

Two local 1080p rehearsals ran under concurrent experiments with SDL's dummy software display. The [first](checks/before/rehearsal.json) showed 253 live frames. Profiling identified repeated full-floor resampling, filling a full image with one colour and reshaping changing text. The [second](checks/after/rehearsal.json) reused one period of the floor texture, drew only exposed regions and assembled cached digits. It presented **945** of up to 1,000 live frames in 19.95 s, about 47 per second. Only two gaps in displayed simulator time exceeded 40 ms. Both input events resolved to the same 4.6 s call. The movement, controls and outcome matched exactly. Display intervals can vary under load. The physics never skips a motor command. These are individual rehearsals, and a real projector may give a different frame rate.
