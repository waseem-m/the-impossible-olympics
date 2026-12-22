# What actually ran

A simple test for a live race is to make a choice after the gun, change the body dynamics and then ask the simulator to repeat that history from the same reset. The Arena records the inputs, scoring and hashes. No recorded pose stream is supplied to that second race.

![Gauge at 8.75 seconds on the two histories](checks/Gauge.jpg)

*The upper Gauge received a manual gravity change at 5 seconds. The lower Gauge followed the original schedule. The clocks and metres match. The experiment includes the controller's responses to earlier changes and the subsequent collision. This single example cannot establish how often low gravity helps.*

## Coverage

- **Checkpoint compatibility.** The base catalog has 105 named selections. Every selection loads a hash-checked policy, advances from zero calls, produces finite poses and issues bounded motor commands. Some entries deliberately share weights. A biped can fall before a schedule is complete.
- **Archived exhibition parity.** The independent [regression check](parity.py) reproduced all 176 earlier recorded Arena lanes from their development keys and checkpoints. The manifest supplied 30 each for Earth, Moon, ice, Medley and hurdles, 20 for weak drive and six for swimming. It checked initial state, policy, full trajectory digest, distance, stop time, validity, fall, contacts and legal jumps. That manifest is optional and lives on the [recorded branch](https://github.com/waseem-m/the-impossible-olympics/pull/6).
- **New competitions.** The [stress test](soak.py) exercises all seven events at each of five clock lengths. It combines extreme physics, late interventions, changes that share a controller boundary, manually placed hurdles and mixed bodies. A cat or swimmer keeps the clock running even after biped falls. The [35 receipts](checks/soak.csv) all reproduced exactly, including 245 delivered requests, 101,237 policy decisions and 458,948 MuJoCo substeps in the first pass. There were 45 falls among 105 entrants. These are engineering cases, with deliberate extremes and repeated athletes. They estimate no performance rate.
- **Interface.** The original 20 unit and integration tests include real controller handoffs to the simulator, a shortened custom schedule, a 100 s course, the post-race comparison, strict receipt checks, button selection and a software-display readback. A selected set of 374 logical frames also matched pixel for pixel across the button-cache change.
- **Challenges.** Four more checks cover the example tickets, cancellation, training seed controls, missing checkpoints and matching the three saved Academy rehearsals from reset. The last requires the optional Academy library and receipts. The other 23 run in the base checkout. In the combined copy each Academy card at seed 3301 reproduces its full receipt, including policy, command and pose hashes and the original scores. Students can edit the setup before starting a new race.

To inspect or regenerate the lightweight checks, run the commands in [the guide](README.md). This additional check writes separate case records and a compact comparison. The table includes version-sensitive digests. Use the same runtime for exact comparisons.

```bash
./run -m arena_runtime.soak results/arena_runtime/new-cases
cmp results/arena_runtime/new-cases/summary.csv arena_runtime/checks/soak.csv
```

## How close was playback to real time?

An in-memory SDL2 display with software rendering ran the actual race loop on the laptop while 20 independent CPU training jobs were active. Each trial used the suggested field on key 45017600. Times begin after loading and end at the bell, before final judging. Report the actual number of distinct 20 ms ticks presented. The full simulation and all motor calls still run when a display tick is missed.

| Event | Simulation | Wall time | Shown / possible ticks | Longest jump in shown time |
|---|---:|---:|---:|---:|
| Earth | 20 s | 20.058 s | 925 / 1,000 | 60 ms |
| Hurdles | 20 s | 20.021 s | 869 / 1,000 | 100 ms |
| Swimming | 20 s | 20.019 s | 978 / 1,000 | 100 ms |
| Medley | 12 s | 12.051 s | 485 / 600 | 80 ms |

The suggested Medley field had no active athlete after 12 seconds. The other three events ran to the 20-second limit. [Paced readings](checks/concurrent.jsonl) include the calls, substeps and verification results. The [earlier display path](checks/original-upload.jsonl) presented 747, 715 and 825 ticks respectively on Earth, hurdles and swimming. Caching the button lettering and writing a full texture directly helped under this workload. These single passes are descriptive. CPU scheduling and background load varied. A physical projector, audio equipment and the laptop's desktop compositor still need a room rehearsal.
