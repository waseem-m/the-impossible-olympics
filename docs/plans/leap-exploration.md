# Did the initial exploration scale degrade Leap?

[Experiment C](tier1-initial-tranche.md) · [Registered follow-up](../../extras/tier1_improvement/exploration.json)

The frozen test supplied with the follow-up found 12/12 finishes with Leap's learned exploration scale, 11/12 with σ = .10, and 6/12 with σ = .30. That tests the immediate effect of action noise on the frozen controller. The paired training experiment tests whether the initial noise scale changes preservation of Leap's deterministic gait after PPO updates.

## Matched design

Experiment C set all six initial standard deviations to .30 for the warm treatment. The follow-up instead copied Leap's six archived `log_std` values exactly and left them trainable. The corresponding initial σ values were .04051, .04120, .04291, .04612, .04109 and .04468. Every other initial actor and critic tensor matched the archived high-noise warm control exactly within seed. Both use fresh Adam, the same CPU trainer, six lanes, 500 commands per lane, γ .99, λ .95, learning rate .00006, and the original reward, timing and reset schedule. The runner uses one uninterrupted PPO fit per seed and pauses after publishing each gated checkpoint.

The same 12 Earth starts and deterministic C judge score every checkpoint. Reused high-noise and frozen receipts match the new trajectories' start, physics and schedule fingerprints. Both new age-zero race traces match frozen Leap exactly. The gate at 450k requires each seed to stay within five percentage points of the frozen finish rate and at least 95% of frozen distance. Here the parent was 12/12 at 73.15 m, so the gate required 12/12 and about 69.49 m in each seed. A genuine improvement required both seeds to retain finish rate and exceed frozen distance by at least 5% at the designated stop. Separate results at 225k capture temporary gains.

## Results

The entries show **20-second finishes / 12 starts** and mean distance on all starts, including falls. Frozen Leap finished **12/12 at 73.15 m** at every comparison.

| New decisions per seed | Seed | Native initial σ | Archived σ = .30 | Distance difference |
| ---: | ---: | --- | --- | ---: |
| 225,000 | 190461 | 12/12 · 74.54 m | 1/12 · 8.46 m | +66.08 m |
| 225,000 | 190462 | 12/12 · 70.17 m | 12/12 · 76.57 m | −6.41 m |
| 450,000 | 190461 | 12/12 · 75.29 m | 2/12 · 16.04 m | +59.25 m |
| 450,000 | 190462 | 12/12 · 68.64 m | 12/12 · 74.31 m | −5.67 m |

**Initial exploration contributed to the early gait loss in seed 190461.** Copying native σ restored all ten finishes the high-noise control lost at 450k, with the same remaining recipe. Both settings kept every finish in seed 190462, where high noise yielded more distance. The benefit is seed-dependent, and the test ends too early to explain the high-noise runs' losses at 900k.

**Both seeds preserved completion through 450k.** The distances were **+2.9%** and **−6.2%** relative to frozen Leap. Seed 190462 fell **0.85 m** short of the predeclared distance gate. The pilot therefore stopped at 450k per seed, **900,000 total training decisions**, and no 900k-per-seed fit occurred. Neither seed reached the +5% improvement threshold at the stopping checkpoint. Frozen Leap remains the Earth benchmark and the reliable deployment choice.

[Per-seed metrics](leap-exploration-evidence.csv) include time to fall, early progress and pitch. [Checkpoint and receipt digests](leap-exploration-manifest.csv) bind the scored policies and archived references. The execution revision was `6ebce21`. The frozen design, per-start receipts, optimizer snapshots and stopping receipt are in `leap-exploration/extras/results/artifacts/leap-exploration-v1/`. Launcher logs are in `leap-exploration-local/`. The motion and native-reader suites passed all ten tests. The older C archive was read only.
