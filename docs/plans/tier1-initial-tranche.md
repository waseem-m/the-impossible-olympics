# Tier 1 training improvements · initial tranche

[Approved plan](tier1-training-improvements.md) · [Frozen registration](../../extras/tier1_improvement/registration.json) · [Frozen-athlete audit](../athlete-audit/README.md)

This development pilot uses the existing Earth Biped race, 125 Hz commands and official 20-second stop and fall judge. Training uses the Tier 1 speed, health and squared-command reward. All outcomes use matched new development starts, with failures kept in the denominator. Training seed is the unit for comparisons between methods.

## PPO and motion preflight

- Compared seven frozen policies with deterministic means and independently matched Gaussian draws on Earth and Moon-to-ice. The selected pass used 224 races and 316,709 commands, including parity and physics probes. Leap qualified as the warm parent. Its 539-input reader and 0.5 clock floor reproduced the native observations and its bounded actor commands exactly over 5,000 commands. The two unsuccessful setup attempts changed only the probe's synthetic counter and the timing of adapter initialization. Both ended before fitting and their logs and partial receipts are preserved.
- Direct evaluation of a Gaussian draw matched PPO's joint log density. The applied control matched the clipped draw. Both the true finite-horizon finish and a fall arrived at the vector environment as terminals. The hand-computed GAE sequence matched SB3 across a terminal and an ordinary rollout boundary. Fitting verifies finite returns and losses and checks the deployed actor tensors. SB3's PPO likelihood-ratio clipping is recorded separately from actuator saturation.
- The 14 substep comparisons retained identical displacement traces. For the six failures, the first 2 ms health-limit crossing was 0–6 ms before the command-grid fall. The other eight runs had no crossing. This justifies keeping the registered decision-grid judge in this sample.
- Archived Tier 1 Earth PPO logs show mean out-of-bounds raw coordinates rising from 11.3% in the first 150 updates to 34.7% in the final 150, even as the mean Gaussian standard deviation fell from 0.498 to 0.076. Approximate KL averaged 0.007–0.015 across the five fixed windows. Deterministic Earth bound dwell was 31–36% among the weak T1 checkpoints and 31% for Leap. Both can use maximal commands. Checkpoint age, joint, support, intervention and proximity to a fall matter more than a pooled association alone. The measured effort signal is the delivered, law-scaled motor command. The frozen stochastic tests use each checkpoint's stored Gaussian scale and are descriptive.
- On preflight Earth starts, Leap finished 8/8 at 73.18 m and the clock-matched parent reproduced the exact deterministic results. The T1s finished 1/24 collectively. Leap finished 0/8 Moon-to-ice races and Switch finished 5/8. These are frozen diagnostics. All A and C training occurs on Earth.

## Controls and accounting

A uses two seeds crossed with four γ/λ settings. Within each seed the four arms start with identical tensors. C uses two different seeds and compares a fresh actor with Leap's six mean tensors. Both C arms share the native reader, .30 initial action standard deviation, fresh matched critic, and fresh Adam. The optimizer and critic from Leap are excluded. Both experiments keep the same six-lane Tier 1 stepping and physical reset schedule. First poses and law tapes are verified against each other by hash within each training seed. Post-fall states can differ, because outcome-dependent falls determine when a matched reset rule is used.

Each fit is 300 PPO updates of 3,000 commands with minibatch size 150 and 10 epochs. Fitting checkpoints are at 0, 75, 150, 225 and 300 updates. Evaluation includes all planned checkpoints. The frozen references are evaluated at the same physical starts once and reused as fixed benchmarks across ages. Twelve starts per policy are for development decisions. Per-start differences characterize policies conditional on training seed. Two seeds support screening for direction and practical size.

## Experiment A · Physical-time discount and GAE

No arm produced a 20-second finish at any of the five measured ages. At the mandatory final, the largest positive change in time to fall came from raising γ alone. It added 0.47 and 0.33 s in the paired seeds and reduced pooled distance by 7.2%. This missed the registered 2 s improvement and 5% distance guardrail. Raising λ alone had opposite effects on time to fall across the seeds. Raising both cut mean distance by 56.1% and reduced time to fall in both seeds. The descriptive interaction on seconds was negative in both seeds. These are short Earth fits with no evidence here about longer fits or hurdle credit assignment. Experiment C therefore used the registered fallback of γ .99 and λ .95.

| γ | λ | Seed | 20 s finishes | Time before fall (s) | Distance (m) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| .990 | .950 | 190451 | 0/12 | 2.96 | 6.49 |
| .990 | .950 | 190452 | 0/12 | 2.80 | 5.85 |
| .998 | .950 | 190451 | 0/12 | 3.44 | 6.32 |
| .998 | .950 | 190452 | 0/12 | 3.13 | 5.13 |
| .990 | .995 | 190451 | 0/12 | 3.09 | 6.52 |
| .990 | .995 | 190452 | 0/12 | 2.37 | 5.47 |
| .998 | .995 | 190451 | 0/12 | 2.29 | 2.80 |
| .998 | .995 | 190452 | 0/12 | 2.11 | 2.62 |

All eight A fits completed once. The first attempt to score them stopped because it tried to read unused legacy metadata from a Tier 1 checkpoint. The corrected evaluator reused every completed A policy and training receipt. The registered starts, model, timing and scoring stayed consistent. The failed attempt remains in the local launch log. The successful A fitting revision was `92dc67b`. The evaluation and C fitting used `3b2e060`.

## Frozen references · same 12 Earth starts

| Frozen athlete | 20 s finishes | Mean distance |
| --- | ---: | ---: |
| length/usual0/4096 | 11/12 | 84.62 m |
| Tempo | 11/12 | 78.04 m |
| horizon/wide/1536 | 12/12 | 77.14 m |
| Leap | 12/12 | 73.15 m |
| Leap's clock-matched parent | 12/12 | 73.15 m |
| Flux | 12/12 | 65.41 m |
| Switch | 12/12 | 62.41 m |
| Tier 1 Earth 86201 | 1/12 | 20.88 m |
| Tier 1 Earth 86202 | 0/12 | 15.62 m |
| Tier 1 Earth 86203 | 0/12 | 7.05 m |

The speed benchmarks have different training recipes and observation channels. Their frozen scores establish performance on identical physical starts. The causal comparisons are within A's seed blocks and within C's matched initialization experiment.

## Experiment C · Transfer helped early and then lost the gait

| Seed | Initialization | Halfway finishes | Halfway distance | Final finishes | Final time upright | Final distance |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 190461 | Leap weights | 2/12 | 16.04 m | 0/12 | 2.52 s | 5.94 m |
| 190461 | Fresh | 0/12 | 1.01 m | 0/12 | 1.26 s | 1.25 m |
| 190462 | Leap weights | 12/12 | 74.31 m | 0/12 | 6.72 s | 24.56 m |
| 190462 | Fresh | 0/12 | 1.52 m | 0/12 | 1.44 s | 1.66 m |

The warm starts began with the same 12/12 finishes and exact race traces as frozen Leap. The seed 190462 warm actor still finished 12/12 and reached 76.57 m at 225,000 decisions. Its counterpart already finished only 1/12. At the final checkpoint the warm actors outlasted their respective fresh controls by **1.27 s** and **5.28 s**. Both warm actors nevertheless lost every finish and finished 91.9% and 66.4% below Leap's mean distance. C failed its usefulness and improvement gates. The earlier strong checkpoint illustrates transient performance and is part of the registered learning curve. It was never promoted as a new deployable winner.

The project ledger assigns Leap **11,796,480 inherited decisions**, yielding **12,696,480 cumulative decisions** per warm endpoint. Both C arms receive 900,000 new decisions, so this is an additional-practice comparison conditional on one parent. Across training ages, the warm seeds averaged 16.68 and 57.00 m by normalized trapezoidal learning-curve area. Fresh seeds averaged 0.91 and 1.14 m. This reflects the head start and its temporary retention. It does not establish new skill acquisition or improvement beyond the frozen parent. The increase from Leap's archived σ ≈ .04 to shared σ .30 materially changed the rollout distribution at initialization. Initial exploration, critic reset and subsequent PPO updates were not varied independently, so the experiment does not identify which caused the deterioration.

**Review decision.** Keep frozen Leap as the reliable Earth controller and Switch and Flux as frozen changing-physics references. The longer-credit settings from A and the fitted C endpoints do not qualify for promotion. If a further training change is approved, one discriminating question is whether Leap retains its gait when PPO starts near the parent's exploration scale, with the original frozen parent as the benchmark. Leave B, C2 and all subsequent fitting gated for owner review.

## Curves and reproducibility

![Per-seed learning curves and two-seed means](initial-tranche-evidence/learning-curves.png)

Light lines show individual seeds. Bold lines weight the two equally. [Time-to-fall curves](initial-tranche-evidence/time-to-fall.png) show matched starts upright through the official horizon. [Learning data](initial-tranche-evidence/learning.csv) · [Curve areas](initial-tranche-evidence/curve-area.csv) · [Seed-level factorial contrasts](initial-tranche-evidence/factorial.csv) · [Frozen references](initial-tranche-evidence/frozen.csv) · [Frozen preflight](initial-tranche-evidence/preflight.csv) · [Archived PPO summaries](initial-tranche-evidence/archived-ppo.csv)

The four C and eight A careers used exactly **10,800,000 fitting commands**, **3,600 rollout updates**, and **720,000 optimizer steps**. At 125 Hz this is 86,400 simulated seconds of training. Fitting took 3,194 summed worker seconds on CPU. The registered evaluation used 521,868 additional commands across 840 races. The preflight cap and fitting budget are separate. An extra 375-command adapter smoke test verified the scoring repair. There were no repeated training jobs. Ten Tier 1 motion and frozen-reader tests passed.

[Checkpoint and evaluation manifest](initial-tranche-evidence/manifest.csv) · [Top-level receipt digests](initial-tranche-evidence/receipts.csv). The raw namespace is `tier1-initial-tranche/extras/results/artifacts/tier1-improvement-initial-v1/` in the workspace. It contains the full per-start receipts, effective plan and reference identities, all checkpoints and optimizer continuation snapshots, and the provenance for each fit. Failed preflight receipts are in the sibling attempt directories. Launcher and error logs are under `tier1-initial-local/`. Original Tier 1 and audit evidence remains in its existing paths.

To reproduce the published tables and figures without fitting or new trajectories, set `OLYMPICS_PYTHON` to the existing project environment and run from the feature checkout. Write to a fresh destination.

```sh
./extras/run -m tier1_improvement.report /absolute/path/to/new-report-evidence \
    --source /absolute/path/to/tier1-improvement-initial-v1
```
