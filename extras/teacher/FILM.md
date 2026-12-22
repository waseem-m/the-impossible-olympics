# Would you trust your future self?

[The Time Machine · 47 seconds with sound](films/The_Time_Machine.mp4) · [Recorded evidence](films/The_Time_Machine.json) · [How this race was assigned](CAST.md)

Pause on the first card and ask which version should run first. Both have the same body, cross the same course and use both policies. Only the order changes. The handoff swaps the command source while the physics continues. A policy may be a good finisher and still be a disastrous teacher for an earlier landing.

One answer comes from **changing the exchange time**. On the [48 new starts](evidence/finish-exam/summary.csv) the later handoff won 42 times against Early and shared six disqualifications. The **student** learned its own 390-weight ending from the later handoff on other starts. It could discard the later network and keep just one extra output. It won 43, lost zero and shared five failures against Early. Against the handoff it won 10, lost 29, tied four legal finishes and shared five failures. Neither clock changes during a run. The magnifier displays consecutive 2 ms simulation poses at one tenth speed. Final deltas use the torso centre.

These are [screening results](CLOSING.md) for two ages of one career. The seven students and simple combinations all count. The [follow-up](OVERTIME.md) requires more training sets, a no-learning transplant control and fresh tests.

## Reproduce the film

Use the project's environment from `extras`. In a separate checkout set `OLYMPICS_CLINIC_EXTRAS` to the absolute path to the [hurdle-clinic branch's extras](https://github.com/waseem-m/the-impossible-olympics/tree/hurdle-clinic/extras). The film uses its examiner and studio. If the branches are together, leave the variable unset. Execute the following to re-run every displayed race, compare the poses and commands to the score file and authenticate the supplied copy.

```sh
./live/run -m teacher.time_machine ../teacher/films --verify
./live/run -m teacher.time_machine ../results/teacher/new-movie
```

The second line renders a new 1080p50 master to a fresh local folder. Optional GPU encoding and a smaller screening copy use the [timing-rival studio](https://github.com/waseem-m/the-impossible-olympics/blob/timing-rival/extras/rival/production.py). Set `OLYMPICS_RIVAL_EXTRAS` to its containing extras folder when working from separate checkouts, make the NVIDIA device visible and use `--gpu`. For a copy, give a new destination followed by `--copy ../results/teacher/new-movie`. H.264 file hashes depend on the encoder. Trajectory and outcome checks are independent of video compression.
