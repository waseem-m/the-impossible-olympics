# Local compute and interrupted work

All Academy fits use the CPU version of the same PPO update, 16 simulator streams per fit, a single PyTorch compute thread and independent process workers. Sixteen workers pull the 112 preassigned primary jobs. A separate pool of four workers runs two blocks of 14 alternate-rate jobs in succession. Each process trains one policy. A machine with fewer cores can run fewer workers and keep each policy's data stream unchanged.

## What can run in parallel?

Separate fits, exams on completed cohorts and software rendering can overlap. One policy still needs the next state of its own simulators to choose the next actions. Increasing a rollout's parallel batch or changing to a different physics engine can change the experiment. We varied the number of independent fits in flight. The [pilot measurements](PILOT_RESULTS.md) include the cost of bringing actions back to the CPU. The policy used small matrices and batches of 16. At that size CPU inference was faster on this laptop during the benchmark. The separate 2,048-input timing favoured CUDA. That was a synthetic inference batch, with no optimizer or physics. We cannot attribute end-to-end training speed to that number.

The driver reported a reset requirement during a separate hardware-video test. GPU probes stopped. No reboot, GPU reset or settings change was part of the experiment. Experimental PPO, physics, software video production and Arena timings can all run without CUDA.

## Reconstruct throughput

Run from `extras/`. On the original disk one can sample the live jobs with `python3 academy/workload.py`. It reads progress in already flushed rollouts, so the counters trail actual training slightly. A live rolling estimate ignores the newest 45 seconds to allow for flushes. No process is controlled by this command. The final version uses each completed fit's monotonic elapsed time and completion-file timestamp, rounded to milliseconds relative to the first start. Wall seconds span the earliest start to the latest finish, including any gaps. The sum of fit durations divided by this span measures mean occupancy. A speedup estimate would require a matched sequential run. The combined throughput counts training decisions in the two study groups, excluding pilot work, exams, interruption cost and additional transfer fits.

```bash
# Original archive only, after final checks produce both ledgers
python3 academy/workload.py --archive results/academy/confirm-1728-partial --out results/academy/workload.json

# Review the compact timing and ledgers
python3 academy/workload.py --check academy/evidence/workload.json
```

When a worker hands off to its next fit, independent clocks and rounding can place two fits on it for an apparent millisecond. This happened in the first wave. We report `peak_1s`, the largest set of fits whose reconstructed intervals cover the same entire second. The raw instantaneous overlap and the total time above that sustained peak stay in the timing record. Neither measure establishes how many CPU instructions ran at once.

Absolute timestamps, hostnames, process IDs and other local workloads are omitted. The original completion timestamps cannot be reconstructed from copied folders or from Git. The checker verifies counts, durations and overlap arithmetic against both ledgers. Operating system scheduling, background load, processor speed, suspension and disk timestamps can all affect timing.

## One interrupted launch

The first training session ended while 16 students were still in their first block. A second command failed to start. The working replacement started from the original seed and initialization, with fresh output folders. The archived trial is kept separately. Every one of its 4,848 complete log rows matched the replacement after excluding only elapsed time. All 48 saved checkpoints matched byte for byte. The audit records update counts, canonical row digests and checkpoint digests by student. Comparing these requires the local archive. Count at least 9,928,704 extra decisions for the old, complete rows. Work between the final flush and interruption is unknown. No interrupted fit is an additional replicate or a candidate for selection.
