# Can the biped pass the exam?

These development pilots informed the [plan](PROTOCOL.md). The [table](evidence/pilots.csv) includes failed starts, repeated exams and every tested rate. Run `python3 academy/check_pilots.py` from `extras/` to audit both source locks, recompute rate selection and check the budgets using the published cells. Running this small check does not import a simulator.

## What we learned before comparing coaches

* After 48 slots in isolated drills, the two students together passed standing on 48/48 starts, recovery on 31/48, vertical jumping on 45/48, flat travel on 22/48, running jumps at markers on 5/48 and both obstacle courses on 0/48. These totals describe two trained policies per drill. Forty-eight starts are not 48 independent training runs. Travel alone can reward hopping. We added a separate gait test and revised the practice incentives as described in the [screen](SCREEN.md).
* We matched 14 cells per learning rate. With two initializations and 24 common starts per coach, 0.00022 gave 19/336 legal finishes and 0.00034 gave 8/336. The prespecified [score](evidence/choice.json) averages the legal fraction and the fraction of obstacles in a valid prefix. Scores were 0.1478 and 0.0868. The first rate won the common choice. Direct alone had more successes at the second rate, motivating the [sensitivity check](ADDITIONAL_CHECKS.md).
* At twice the screen length, Direct completed a legal 24 m race at either rate on a fresh set of pilot starts. The results justify attempting the longer study. Low finish rates remain a serious risk.

| Direct, seed 3201, 256 slots | Legal / 24 | Mean valid prefix / 3 | All legal jumps / 72 | Any bar contact / 24 | Falls / 24 |
|---|---:|---:|---:|---:|---:|
| 0.00022 | 3 | 1.458 | 37 | 17 | 17 |
| 0.00034 | 1 | 1.125 | 27 | 15 | 21 |

Hits and falls can occur on the same attempt. An athlete may make a valid jump after an earlier miss. A prefix stops at the first miss. Both 64-slot snapshots matched the shorter runs exactly. A second simulation of the entire pilot exam set reproduced the recorded fields for 3,852 trials in 268 cells. The feasibility fits and screen cost 162,529,280 decisions in 48 fits. The full paired comparison uses fresh seeds.

## Can concurrent work help?

[Inference timings](evidence/hardware.json) used the same trained pilot, 64-dimensional float32 synthetic inputs and the six clipped mean outputs, with the inputs and final actions in CPU memory. Each cell is the median of seven groups of 120 evaluations after warm-up. The GPU shared the laptop with other work. Figures are microseconds **per batch**, excluding MuJoCo and PPO updates.

| Observations | One CPU thread | RTX 5090 laptop |
|---:|---:|---:|
| 1 | 38 | 846 |
| 16 | 32 | 833 |
| 256 | 159 | 769 |
| 2,048 | 1,126 | 699 |

A large homogeneous batch benefited. The sixteen observation vectors in one practice decision are needed before the next physics step. Different students have different weights. We used independent single-threaded CPU processes across students, kept the same 16 streams per student, and overlapped the interface and verification work. These measurements cannot predict total training time on an idle GPU. A later hardware video conversion stalled during a driver fault. We stopped GPU work and used the CPU for visuals. No benchmark output enters the scientific comparison. `academy.compute` is an optional standalone timing tool for a healthy machine.

## Reproduce from an empty results directory

Use the project's Linux environment and run in a fresh checkout under `extras/`. The two initial single-skill groups used version 1 at commit `bf47596`. The current version 1 option retains those practice rewards. For a source-identical reconstruction, run the first two commands in that historical checkout and copy the resulting `solo` and `norm` directories into the new checkout's empty `results/academy/` before continuing. Use the current examiner for the physical tests. Keep old records if re-running the experiment.

```bash
./run -m academy.train solo --arms stand recover up run stride low race --seeds 3101 3102 --slots 48 --workers 14
./run -m academy.train norm --arms run race --seeds 3101 3102 --slots 48 --workers 4 --normalize
arms=(direct ramp academy mix revisit no-up run-first)
options=(--version 2 --floor .00004 --gamma .993 --lam .965 --hold .50)
for r in 22 34; do
  ./run -m academy.train "rate$r" --arms "${arms[@]}" --seeds 3201 3202 --slots 128 --workers 7 --lr ".000$r" "${options[@]}"
  ./run -m academy.train "duration$r" --arms direct --seeds 3201 --slots 256 --interval 16 --workers 1 --lr ".000$r" "${options[@]}"
done
./run -m academy.pilots --replay $(./run -c 'from academy.pilots import FILES; print(*FILES)')
./run -m academy.checks screen
./run -m academy.pilots
```

Run `./run -m academy.pilots --verify --replay` with the same list of exam names to independently integrate the policies a second time. It writes to a separate directory and checks the original outcomes field by field. The screen and comparison digests refer to paths relative to `extras/`. The checker resolves the published copy of the selected rate under `academy/evidence/`. Wall times and serialized checkpoint hashes can depend on the software stack. This run used PyTorch 2.11.0+cu130, SB3 2.9.2 and MuJoCo 3.12.0.
