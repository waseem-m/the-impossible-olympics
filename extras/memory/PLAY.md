# Ask the athletes to stop

**Live development demonstration.** The athlete is answering a command. It might do something completely different. Try the same three athletes on the same start under two commands before moving to a different training seed. One draw illustrates behaviour. The experiment averages over all scheduled seeds and starts.

## Run

Use the project's [Live Arena environment](../arena_runtime/) from the repository root with the actor library in `extras/memory/athletes`. No training archive, network service or GPU required. This launcher creates a local window.

```bash
extras/memory/play
extras/memory/play --fullscreen --seed 4101 --task recover
```

1. Leave the opening trio and the default start in place. Click **Hold the mark**. Press **U** until you see unit 4. Press **Space**. Watch for the last 400 ms. An athlete can stay on its feet and still fail by moving out of bounds.
2. Press **Esc**, go to unit 128 with **U** and vote on who can still stop. Run it. With **C**, ask those same athletes to run 16 m. That checks whether a successful stand simply reflects an athlete that cannot move.
3. Try **Surprise push**. The arrow shows an 80 ms disturbance. Replay slowly. Does the athlete stay up, return to the mark and settle?
4. Try **24 m hurdles**. This time the first legal finisher wins. **Q** brings up the lineup with Direct and Progressive. **R** in setup asks for a new classroom draw. **D** restores the preassigned start 414000.

Click the menu or use the keyboard. Setup **1–3** changes one athlete, **←/→** changes the common training seed (4101–4116), **U** cycles through units 4, 28, 64 and 128, and **Q** cycles through lineups. Each unit costs 98,304 environment decisions. Changing age changes all three checkpoints. **F** toggles full screen. During a race **Space** pauses and **S** toggles quarter speed. After scoring **Space** replays, **S** replays slowly and **R** runs the same choices again. During replay **←/→** steps through individual 2 ms physics samples. **Esc** returns to setup or exits.

## Inspect

The program runs three independent MuJoCo environments, four physics samples per motor command, from the same initialization. It draws one common scale using the observed poses and keeps the frozen policies independent. The hurdle exam uses the [Academy rules](../academy/). Other exams give a pass or a reason for failing. A fast fall never earns a win. The result screen records the commands and poses for independent replay.

The default receipt directory is `extras/results/memory/live`. Use `--folder` to change it. Pass a receipt back to the launcher to recompute actions, motions and verdicts from reset. It will reject changes to the body record, actor weights or result.

```bash
extras/memory/play --verify path/to/memory-RECEIPT.json
cd extras
./live/run -m unittest memory.test_recall
```

The classroom selector accepts only start 414000 or fresh classroom keys 41400000–41499999. The final study uses its own scheduled starts. See the [primary protocol](PROTOCOL.md) and [extension](EXTENSION.md).
