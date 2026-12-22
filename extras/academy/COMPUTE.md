# Local compute and interrupted work

All Academy fits use the CPU version of the same PPO update, 16 simulator streams per fit, a single PyTorch compute thread and independent process workers. Sixteen workers pull the 112 preassigned primary jobs. A separate pool of four workers runs two blocks of 14 alternate-rate jobs in succession. Each process trains one policy. A machine with fewer cores can run fewer workers and keep each policy's data stream unchanged.

## What can run in parallel?

Separate fits, exams on completed cohorts and software rendering can overlap. One policy still needs the next state of its own simulators to choose the next actions. Increasing a rollout's parallel batch or changing to a different physics engine can change the experiment. We varied the number of independent fits in flight. The [pilot measurements](PILOT_RESULTS.md) include the cost of bringing actions back to the CPU. The policy used small matrices and batches of 16. At that size CPU inference was faster on this laptop during the benchmark. The separate 2,048-input timing favoured CUDA. That was a synthetic inference batch, with no optimizer or physics. We cannot attribute end-to-end training speed to that number.

The driver reported a reset requirement during a separate hardware-video test. GPU probes stopped. No reboot, GPU reset or settings change was part of the experiment. Experimental PPO, physics, software video production and Arena timings can all run without CUDA.

### A second look at parallel work

On 21 December, after a separate system restart, a small FP32 check passed. We limited new GPU work to optional, single-process CUDA calculations. We left the hardware-video path disabled. The [repeated forward-pass test](evidence/hardware-21.json) used the same pilot, inputs and seven timing rounds as the [first test](evidence/hardware.json). The later test is on a quieter machine. Do not combine the timing samples.

| Input observations per forward pass | CPU median, µs | GPU median, µs |
|---:|---:|---:|
| 1 | 6.57 | 39.00 |
| 16 | 10.73 | 39.19 |
| 256 | 67.11 | 51.02 |
| 2,048 | 485.82 | 70.66 |

The **16** row matches a single training worker's batch during simulation. The **2,048** row can apply to a fixed collection of recorded states. A CPU rollout cannot send 2,048 future observations ahead of time. Subsequent states depend on the commands it receives.

### Can two streams help?

The [numerical check](parallel.py) replays seven Academy lessons with the curriculum's end-of-lesson policies at seed 3301, starting from 333001. It selects 2,048 evenly spaced observation rows from the concatenated histories. No interpolation is used. Each entry in the library sees those same inputs, including states the entry might never reach on its own. The output is six clipped means. The benchmark never sends a GPU action to a simulator.

| Library | Entries | Distinct policies | CPU, one thread | One CUDA stream | Two CUDA streams | Largest absolute GPU difference |
|---|---:|---:|---:|---:|---:|---:|
| [Shared checkpoints](evidence/parallel-public2.json) | 273 | 264 | 483.1 ms | 5.40 ms | 5.37 ms | 8.95 × 10⁻⁷ or less |
| [Local checkpoints](evidence/parallel-full.json) | 3,312 | 3,020 | 9,395.1 ms | 105.62 ms | 108.27 ms | 1.08 × 10⁻⁶ or less |

Each time is a median over six passes after warm-up, with eight policies per group. CUDA configurations alternate order. Each stream can process a different group. Timings include the copy of outputs back to host memory, with inputs and policies resident on the device. Input collection, initial uploads and error checks are excluded. The laptop was concurrently running 23 other CPU workers. The single low-priority CPU thread faced contention. Differences between adjacent timings are often larger than the difference between stream medians. A second stream adds no clear benefit here. These numbers do not estimate end-to-end training speed.

Every tested output was within 0.00005 of the CPU matrix calculation. The source policies' single-step CPU commands differed from their batched CPU equivalents by at most 4.77 × 10⁻⁷ on these rows. Even such small numerical changes can affect a contact later in a race. Science, receipts and playback therefore keep the original unbatched CPU controller for evaluation. Concurrent CPU workers handle independent jobs. The GPU is optional for bulk checks.

From `extras/` use a new destination each time. The default works entirely on CPU. Enable CUDA explicitly only on a healthy device. The program retains the CPU result if CUDA is unavailable, lacks memory or reports a runtime error. If the driver itself stops responding, end the test and use the first command on a fresh path.

```bash
./run -m academy.parallel results/academy/check-cpu.json
CUDA_VISIBLE_DEVICES=0 ./run -m academy.parallel results/academy/check-cuda.json --cuda
```

Use `--extra PATH_TO_ALL_STUDENTS` to replace the compact graduate selection with the local supplementary library described in [deployment](DEPLOYMENT.md). Machine speed is incidental to accuracy. The measurement files include all six times and the observation and library digests.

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
