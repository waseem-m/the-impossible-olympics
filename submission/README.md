# Run and reproduce The Impossible Olympics

[Course report](../docs/reports/Impossible_Olympics_Report_20p.pdf) · [Extended report](../docs/reports/Impossible_Olympics_Report_32p.pdf) · [Project home](../README.md)

Run the commands from the **repository root**. The three routes below answer different questions.

| Goal | Command | What you should see |
| --- | --- | --- |
| Check the reported numbers offline | `python3 submission/check_results.py` | Seed means and standard deviations, matched wins and legal finish counts |
| Train a policy from scratch | `./submission/run train` | 3,072 decisions, a verified checkpoint reload and ten short development races |
| Simulate frozen policies on a new track | `./submission/run race` | Twelve race outcomes across four events, with the courses and weight identifiers |

The first command uses only the standard library. The other commands require the environment below. All three work without a GPU, desktop, private storage mount or research service.

## Environment

Use Linux x86-64, Bash, Git and Python 3.12 with the `venv` module. We tested CPython 3.12.15, CPU PyTorch 2.11.0, MuJoCo 3.12.0 and NumPy 2.3.1. The [constraints](constraints-cpu.txt) capture the tested package versions. Only installation needs internet access after cloning.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -c submission/constraints-cpu.txt torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -c submission/constraints-cpu.txt -r extras/requirements.txt
.venv/bin/python -m pip check
./submission/run verify
```

On Debian or Ubuntu, install the matching `python3.12-venv` package if Python cannot create the environment. For a different environment location set `OLYMPICS_PYTHON` to the absolute path of its Python executable. Use the [launcher](run) to keep the historical and extended Python modules separate. The original wrappers configure the import paths for the supplied Gymnasium and Stable-Baselines3 sources and limit numerical threads.

`verify` runs the report calculations, their regression tests, [archive consistency checks](../docs/rl-study/check_standard.py), the Tier 1 table and segment checks and a headless exhibition. It exits on the first error. Training is a separate, explicit command.

## Follow one policy from observation to action

The first study asks how well a Cat can move forward in 12.8 seconds when the laws of physics change. The [training entry point](train_agent.py) calls the research implementation directly.

1. **Observe.** [`Race.obs` and `Race.step`](../finals/core/arena.py) supply eight pose entries, nine scaled velocities, three physics readings and a clock. The Cat commands six motors. Each command advances five MuJoCo substeps. Reward is signed forward displacement in this comparison.
2. **Collect experience.** [`schedule`](../finals/core/arena.py) switches conditions during practice while balancing exposure across six environments. [`build`](../finals/learning.py) creates separate two-layer actor and critic networks with 64 tanh units per layer. The actor defines a Gaussian over actions. The critic predicts future return. During training, the simulator receives bounded commands while learning uses the sampled actions.
3. **Update.** [`OnPolicy.train`](../finals/learning.py) audits each batch and dispatches to the chosen update. PPO uses [generalized advantage estimates](../finals/vendor/stable_baselines3/common/buffers.py) and the [Stable-Baselines3 clipped objective](../finals/vendor/stable_baselines3/ppo/ppo.py). The clip limits the benefit of making a sampled action much more or less likely in a single update. The comparison uses γ = 1, λ = 0.95, learning rate 0.0003, clip width 0.1 and ten passes of 128-sample minibatches. Six runs of 256 decisions yield 120 optimizer steps per round. REINFORCE, its baseline variant and the one-step actor–critic each make one update per round, so simulator exposure is matched while optimizer work differs.
4. **Evaluate.** [`instantiate`](../finals/batch.py) checks the saved configuration and final weights. [`action`](../finals/core/train.py) uses the clipped policy mean. Each comparison start gets four fixed courses and six changing courses. Compute the mean displacement in each family, then average the two means with equal weight. This gives one score per trained policy. The reported spread is the sample standard deviation across training seeds.

For the later competitions, see [running](../extras/tier1/lane.py), [hurdles](../extras/tier1/obstacles.py), [training](../extras/tier1/train.py), [self-distillation](../extras/tier1/refinement.py), [rivals](../extras/tier1/rivals.py) and [fixed-distance adjudication](../extras/fixed_race/sim.py). The studies have different clocks, rewards and observation interfaces. Each uses its own protocol.

## Repeat the Cat algorithm comparison

```bash
./submission/run train
./submission/run train --full --seed 60017
./submission/run train --full
```

The two-round example checks the pipeline. Near-zero progress is normal. The second command repeats a single full run. The third trains all five seeds sequentially, including 60017. Choose either full command to avoid repeating a seed. By default the launcher uses temporary storage. To retain the runs, supply a **new absolute path** outside the checkout, for example `./submission/run train --full --out "$HOME/olympics-ppo-repeat"`. Each run saves configuration, checkpoints, training metrics, a completion record and `races.csv`. Existing destinations are rejected.

The [protocol](../finals/protocol.py) fixes 512 rounds × 1,536 decisions = **786,432 decisions per seed**. Full evaluation uses ten starts × ten courses per seed. The launcher prints each difference from the archived score. In our CPU check the training portion took about 197–200 seconds per seed with five single-threaded processes running concurrently. Allow time for evaluation and machine-specific differences.

| Training seed | 60017 | 60033 | 60049 | 60065 | 60081 | Mean ± sample SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PPO displacement (m) | 40.0240 | 37.6564 | 45.0404 | 37.7390 | 42.9212 | **40.68 ± 3.25** |

To reproduce the other methods, substitute a method name in `./submission/run train --full --method reinforce`. The [settings](../finals/design/COMPARISON_CHOICE.md) were chosen before comparison. Hardware or numerical library changes can cause trajectories to diverge. Keep all seeds and record any discrepancies.

| Command option | Change | Archived mean ± SD (m) |
| --- | --- | ---: |
| `reinforce` | Monte Carlo policy gradient | 9.06 ± 4.20 |
| `baseline` | Monte Carlo with learned baseline | 7.88 ± 9.42 |
| `actor-critic` | One-step temporal difference | 0.55 ± 0.57 |
| `ppo-one-pass` | One pass over each rollout | 24.00 ± 2.71 |
| `ppo-td` | PPO with λ = 0 | 6.35 ± 5.04 |
| `ppo-returns` | PPO with λ = 1 | 20.22 ± 3.48 |
| `ppo-wide-clip` | Clip width 0.2 | 38.56 ± 5.98 |

## Run the four fixed-distance exhibitions

```bash
./submission/run race
./submission/run race --body cat --sport running --course alternate --block 3
./submission/run race --body biped --sport hurdles --course hard --extended --block 2
```

[The race driver](race.py) loads [hash-checked Tier 1 athletes](../extras/tier1/portable.py). Select training block 1, 2 or 3. In running, Earth only, Static and Switching describe exposure to physical changes during training. In hurdles, Standard, Randomized and Rival describe how training layouts were chosen. Competitors within an event share a demonstration start and course. The driver checks the initial state and physics fingerprints. Running varies physics by position. Hurdles require legal clearance. A failure shows its cause and progress. Finishing speed is distance divided by elapsed time.

| Event | Primary | Extended |
| --- | --- | --- |
| Biped running | 50 m / 40 s | 100 m / 80 s |
| Cat running | 110 m / 40 s | 220 m / 80 s |
| Biped hurdles | 24 m / 12 s | 48 m / 24 s |
| Cat hurdles | 80 m / 30 s | 160 m / 60 s |

These races demonstrate the [corrected judge](../extras/correction/README.md) using three public exhibition keys. They are separate from the scientific panels and cannot establish a ranking. To see the earlier Tier 1 format in a window, install the SDL2 runtime and run `./extras/tier1/play`. Use **B** for body, arrow keys for event and **Space** to start. The [Stadium](../extras/stadium/README.md) and [Population Arena](../extras/population/README.md) installations use additional research-laptop assets.

## Trace results back to evidence

Table numbers refer to the 20-page / 32-page reports. [The standard-library checker](check_results.py) reads the committed evidence directly.

| Tables | Source and check |
| --- | --- |
| 2 / 1 | [Algorithm scores](../finals/generated/tables/algorithm_seed.csv). Select round 512, check balanced family weights and summarize five seeds per method. |
| 3 / 2 | [PPO components](../finals/generated/tables/components_seed.csv). Verify that the reference uses the same PPO scores. Lowercase `td` here means PPO with λ = 0. |
| 4 / 3 | [Reward comparison](../finals/generated/tables/credit_seed.csv). Use the overall upright-credit score for each of eight seeds. |
| 5 / 5 | [Timed Cat packet](../extras/tier1/evidence/scores/cat-running.json.gz). Verify its digest and match 3 seeds × 5 events × 96 starts. Earth-only (T1), static (T5) and switching (T6) win 1,004, 258 and 178 races respectively. |
| 10–11 / 16–17 | [Corrected Final Robustness](../docs/rl-study/corrected-replication/Final-confirmation.csv). Verify all six distance/tier cells for 78 policies and recompute completion rates and differences for Living, Mix2 and Mix2-C (seed 209102, 12,582,912 additional decisions). |

**Evidence limits.** The [Tier 1 results](../extras/tier1/evidence/tables/scores.csv) describe their original panels. Later [corrected results](../docs/rl-study/corrected-replication/README.md) use a separate protocol. The repository includes selected policies, compact scores and analysis code. It omits bulk training archives, some later checkpoints and individual confirmation trajectories. Aggregate counts alone cannot reconstruct paired gains and losses, joint-finisher speeds or resampled intervals. The timed studies score metres, including possible inverted movement. The fixed-distance studies count legal finishes and report speed separately.

## Version and integrity checks

Record `git rev-parse HEAD` and `.venv/bin/python -m pip freeze` with a repeat. `git log --first-parent --oneline` shows the integrated changes. The [original study](../finals/README.md), [Tier 1](../extras/tier1/COURSE.md) and [later correction](../extras/correction/README.md) represent different revisions. Machine paths in archived receipts are provenance only. The root `edition.sha256` describes the earlier edition at `c0d8b0f`. Use the checks above for the current checkout.

The historical `tier1.replicate` preflight checks the exact original source hashes. Later corrections changed those sources. To verify its original prerequisites, use a full Git clone and extract the Tier 1 commit in a temporary directory. This checks the inputs without launching training or changing the active branch.

```bash
snapshot="$(mktemp -d)"
git archive 32df914a4895d6956b8d3333db94634c96ed110e | tar -x -C "$snapshot"
interpreter="$PWD/.venv/bin/python"
(cd "$snapshot" && OLYMPICS_PYTHON="$interpreter" OLYMPICS_STORAGE=local OLYMPICS_WORKSPACE="$snapshot" ./extras/run -m tier1.replicate)
```

For the original five test modules, use the SDL2 runtime with a dummy video driver.

```bash
SDL_VIDEODRIVER=dummy SDL_RENDER_DRIVER=software ./extras/live/run -m unittest \
  tier1.test_motion tier1.test_design tier1.test_uncertainty tier1.test_readout tier1.test_studio
```

[Original code and media credits](../finals/CREDITS.md) · [Extension credits](../extras/CREDITS.md) · [Third-party sources and notices](../extras/vendor/SOURCES)
