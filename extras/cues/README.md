# What happens if you take away the hurdles?

[28.7-second film](films/The_Invisible_Hurdle.mp4) · [All 112 graduates](COHORT.md) · [Selected case and limits](CASE.md) · [Plan](PROTOCOL.md)

The same frozen brain, the same reset and three empty lanes. An obstacle observation switches the motion well before the first imaginary hurdle. This observation study supplements the [registered Memory Coach comparison](https://github.com/waseem-m/the-impossible-olympics/tree/memory-coach/extras/memory). It leaves the rewards, learners and original tests intact.

## Reproduction from the project environment

Run from `extras`. The included actor has only the six deterministic mean arrays. The first command tests the sensor masks and actual simulator, the second reconciles the published observations with the native test records, and the third repeats the body and motor substitutions.

```bash
./run -m unittest cues.test_cues
./run -m cues.single
./run -m cues.stride
./run -m cues.field
```

The film uses key 411000, the first matched reset of the selected graduate. During the replay two 2 ms physics ticks elapse between successive 50 Hz frames. The two holds identify the first reading and fall. The dashed marker is visible only while the policy sees an obstacle. With the [clinic stage](https://github.com/waseem-m/the-impossible-olympics/blob/hurdle-clinic/extras/clinic/stage.py) installed or supplied through `OLYMPICS_CLINIC_EXTRAS` (an absolute path to that branch's `extras`), run `./live/run -m cues.screen ../cues/films --verify` or give a new target directory without the flag to encode.

For full integrations from private training checkpoints, set `OLYMPICS_MEMORY_EXTRAS` to the absolute path of the Memory Coach `extras` directory. Use a fresh destination per command. Run `./run -m cues.collect results/probe/first --part first` and repeat for `signal` and `old`. The `group` part takes lists of training seeds and methods, for example `--part group --seeds 4101 4102 --methods plain coach recent review late direct progressive`. It reuses the selected runner's observations from the first part. Every group contains its exact design, dataset digest and deterministic policy fingerprints.
