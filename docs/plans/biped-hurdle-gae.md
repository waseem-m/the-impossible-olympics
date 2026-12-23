# Experiment B · Biped hurdle GAE replication

[Approved plan](tier1-training-improvements.md#b--establish-an-informative-hurdle-gae-replication-budget) · [Registration](../../extras/tier1_improvement/hurdle_gae.json) · [Historical age gate](evidence/wide-age-gate.csv)

The historical Wide and WideShort pair used one continuation seed. At update 384 it finished 65/96 and 53/96 on the frozen age-gate panel. This test checks whether that early advantage repeats across three fresh paired continuation seeds from the same original parent.

## Design and verification

- Both arms inherit `reserve/again/384` with the historical actor/critic expansion, fresh Adam, and the same fixed task and reward. Within each continuation seed, only GAE λ differs (.995 in Wide, .950 in WideShort). γ is .998. Each fit uses 8 lanes, 512 steps per lane, minibatches of 512, and seven PPO epochs. The original 1,536-update learning-rate schedule stays in place, from .000060 toward .000009. Interruption after update 384 leaves the learning rate at .00004725. Each arm adds 1,572,864 decisions to 7,077,888 inherited decisions, for 8,650,752 lifetime decisions at update 384. Six fits use 9,437,184 new commands and 129,024 optimizer minibatch steps.
- Both old seed-13001 initial states and all eight first-rollout digests reproduced exactly in two isolated 4,096-command probes without optimizer steps. The archived source digests for `practice.py` and `running.py` differ from current source, so this verifies operative equivalence for the observed first rollouts and match checks, with no claim of line-by-line historical source identity. The registered paired continuations verify identical initial tensors and first-rollout observations, samples, rewards, episode starts, values and log probabilities, with λ-dependent advantages and returns.
- Score the frozen checkpoints at updates 0, 96, 192, 288 and 384, always on the same 12 new starts per panel. Ordinary, +2 cm height, ±0.5 m spacing and their combination contribute equal weight. The deterministic, 12-second Biped benchmark uses the historical native observations, real hurdle collisions, and independent 2 ms clearance and landing adjudication. A frozen age-gate trajectory replay matched the benchmark's start, physics, trace and verdict. Each scored barrier has a substep record in the raw receipt.
- Final race scoring awards a paired win to a legal finisher over a failure, then uses the official integer finish tick if both finish. Equal ticks tie. Two failures have no race winner. Times are compared within joint finishers. Failure labels use exclusive priority: collision, fall during the judge's 200 ms landing window, other fall, timeout, other missing legal clearance.
- Each panel covers all six hurdle orders twice. The registered gate requires Wide to gain at least 8 percentage points on pooled legal finishes, gain in at least two of three seed pairs, and lose at most 5 points on the combined panel. Per-start pairs inform reliability of these fixed policies. The three continuation seeds remain descendants of one specialist training history.

## Mandatory final results

**The early Wide advantage did not replicate.** Wide finished **60/144** compared with **83/144** for WideShort, a **16.0 percentage-point deficit**. Wide led in **zero of three** seed pairs and had a **27.8-point deficit** under combined height and spacing shifts. All three advancement checks failed.

| Continuation seed | Wide legal | WideShort legal | Wide minus WideShort | Race wins Wide / WideShort | Ties | No winner |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 190501 | 19/48 | 21/48 | −4.2 pp | 9 / 20 | 0 | 19 |
| 190502 | 15/48 | 17/48 | −4.2 pp | 10 / 16 | 0 | 22 |
| 190503 | 26/48 | 45/48 | −39.6 pp | 20 / 27 | 0 | 1 |
| **Pooled** | **60/144** | **83/144** | **−16.0 pp** | **39 / 63** | **0** | **42** |

On the 41 paired races both finished, Wide took 0.147 s longer on average and 0.028 s longer at the median paired difference. This time contrast is conditional on legal finishes by both policies.

| Panel | Wide legal | WideShort legal | Wide minus WideShort |
| --- | ---: | ---: | ---: |
| Ordinary | 20/36 | 19/36 | +2.8 pp |
| Higher hurdles | 15/36 | 19/36 | −11.1 pp |
| Shifted spacing | 13/36 | 23/36 | −27.8 pp |
| Height and spacing | 12/36 | 22/36 | −27.8 pp |

Wide's ordinary-course result combines gains in seeds 190501 and 190502 with a large loss in seed 190503. All three Wide continuations lost legal finishes on the combined panel. The dominant failure difference was collision. Wide produced **69 contact failures** versus **32** for WideShort, including 21 versus 8 on spacing and 22 versus 8 on the combined panel. Wide had 14 other falls, one missed legal clearance, zero classified landing falls and zero timeouts. WideShort had 26 other falls, three classified landing falls and zero timeouts or missed legal clearances. The exclusive collision label takes priority when a trial also falls. Per-seed and per-panel counts are in the learning table.

## Learning curves and archived references

![Biped hurdle learning curves and final panel effects](biped-gae-evidence/learning-curves.png)

The common starting policy finished 14/48 for each seed. Pooled legal finishes at 96, 192, 288 and 384 updates were **26, 31, 45, 60** for Wide and **61, 62, 47, 83** for WideShort out of 144 at each age. The normalized trapezoidal area was **26.6%** versus **40.4%**, averaging the three seed curves equally. The seed-level curves show substantial variability and nonmonotonic performance.

On these same new starts the frozen parent finished **14/48**, archived Wide at update 1,536 finished **47/48**, and archived WideShort finished **37/48**. The historical later result remains positive in its original continuation. The new result argues against relying on the 384-update advantage for this parent across new continuation seeds. It leaves the longer-budget question open. Frozen Leap remains the separate Earth running reference.

[Learning and failure counts](biped-gae-evidence/learning.csv) · [Curve areas](biped-gae-evidence/areas.csv) · [Per-seed and panel race results](biped-gae-evidence/final-pairs.csv) · [Frozen comparators](biped-gae-evidence/frozen.csv) · [Gate results and receipt hashes](biped-gae-evidence/summary.json)

## Evidence and stopping point

All six fits completed once and consumed exactly **9,437,184** new fitting commands in **3,675 summed CPU worker seconds**. The 33 scored checkpoints used 1,584 development races and 1,292,878 evaluation commands. Starts and physical configuration fingerprints matched across every scored policy. Ten motion and frozen-reader tests passed. Original training, checkpoint and audit archives were read only.

The execution revision is `a19bd20`. The shared data is accessible under `biped-hurdle-gae/extras/results/artifacts/biped-gae-replication-v1/` and includes exact configs, progress logs, all checkpoints, and the per-start legal verdicts. The separate `biped-gae-preflight-v1/` contains the historical no-update probes. [Checkpoint and evaluation manifest](biped-gae-evidence/manifest.csv).

To reproduce the compact results without running any new trajectories, set `OLYMPICS_PYTHON` to the project environment and run from the checkout with an unused destination.

```sh
./extras/run -m tier1_improvement.hurdle_gae_report /absolute/path/to/report-evidence \
    --source /absolute/path/to/biped-gae-replication-v1
```

Experiment B is complete. The advancement gate failed. No confirmation, C2, or Tier 2 work was started.
