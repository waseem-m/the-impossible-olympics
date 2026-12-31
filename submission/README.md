# Run and reproduce The Impossible Olympics

[V4.1 course submission](../docs/reports/Impossible_Olympics_Report_20p.pdf) · [Supplementary report](../docs/reports/Impossible_Olympics_Report_32p.pdf) · [Table and figure map](EVIDENCE.md) · [Project home](../README.md)

Run the commands from the **repository root**. The three routes below answer different questions.

| Goal | Command | What you should see |
| --- | --- | --- |
| Check the reported numbers offline | `python3 submission/check_results.py` | Tables 2–11 point estimates, figure data, paired outcomes and selection audit |
| Train a policy from scratch | `./submission/run train` | 3,072 decisions, a verified checkpoint reload and ten short development races |
| Simulate frozen policies on a new track | `./submission/run race` | Twelve race outcomes across four events, with the courses and weight identifiers |

The first command uses only the standard library. Its launcher equivalent is `./submission/run check`. The other commands require the environment below. All three work without a GPU, desktop, private storage mount or research service.

## Environment

Use Linux x86-64, Bash, Git and Python 3.12 with the `venv` module. Full verification uses the SDL2 runtime (on Ubuntu, `libsdl2-2.0-0`) with a dummy video driver. No window opens. We tested CPython 3.12.15, CPU PyTorch 2.11.0, MuJoCo 3.12.0 and NumPy 2.3.1. The [constraints](constraints-cpu.txt) capture the tested package versions. Only installation needs internet access after cloning.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -c submission/constraints-cpu.txt torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -c submission/constraints-cpu.txt -r extras/requirements.txt
.venv/bin/python -m pip check
./submission/run verify
```

On Debian or Ubuntu, install the matching `python3.12-venv` package if Python cannot create the environment. For a different environment location set `OLYMPICS_PYTHON` to the absolute path of its Python executable. Use the [launcher](run) to keep the historical and extended Python modules separate. The original wrappers configure the import paths for the supplied Gymnasium and Stable-Baselines3 sources and limit numerical threads.

`verify` runs the report calculations, their regression tests, [archive consistency checks](../docs/rl-study/check_standard.py), the historical Tier 1 table and segment checks, Table 1 policy interfaces, Table 11 bootstrap intervals, six learning tests, 26 Tier 1 tests and a headless exhibition. It exits on the first error. The tests include small temporary training and recovery checks. Full-budget training requires an explicit command.

## Follow one policy from observation to action

The first study asks how well a Cat can move forward in 12.8 seconds when the laws of physics change. The [training entry point](train_agent.py) calls the research implementation directly.

1. **Observe.** [`Race.obs` and `Race.step`](../finals/core/arena.py) supply eight pose entries, nine scaled velocities, three physics readings and a clock. The Cat commands six motors. Each command advances five MuJoCo substeps. Reward is signed forward displacement in this comparison.
2. **Collect experience.** [`schedule`](../finals/core/arena.py) switches conditions during practice while balancing exposure across six environments. [`build`](../finals/learning.py) creates separate two-layer actor and critic networks with 64 tanh units per layer. The actor defines a Gaussian over actions. The critic predicts future return. During training, the simulator receives bounded commands while learning uses the sampled actions.
3. **Update.** [`OnPolicy.train`](../finals/learning.py) audits each batch and dispatches to the chosen update. PPO uses [generalized advantage estimates](../finals/vendor/stable_baselines3/common/buffers.py) and the [Stable-Baselines3 clipped objective](../finals/vendor/stable_baselines3/ppo/ppo.py). The clip limits the benefit of making a sampled action much more or less likely in a single update. The comparison uses γ = 1, λ = 0.95, learning rate 0.0003, clip width 0.1 and ten passes of 128-sample minibatches. Six runs of 256 decisions yield 120 optimizer steps per round. REINFORCE, its baseline variant and the one-step actor–critic each make one update per round, so simulator exposure is matched while optimizer work differs.
4. **Evaluate.** [`instantiate`](../finals/batch.py) checks the saved configuration and final weights. [`action`](../finals/core/train.py) uses the clipped policy mean. Each comparison start gets four fixed courses and six changing courses. Compute the mean displacement in each family, then average the two means with equal weight. This gives one score per trained policy. The reported spread is the sample standard deviation across training seeds.

For the later competitions, see [running](../extras/tier1/lane.py), [hurdles](../extras/tier1/obstacles.py), [training](../extras/tier1/train.py), [historical Cat recovery](../extras/tier1/refinement.py), [rivals](../extras/tier1/rivals.py) and [fixed-distance adjudication](../extras/fixed_race/sim.py). The studies have different clocks, rewards and observation interfaces. Each uses its own protocol.

## How Living learns from its frozen parent

[Living's continuation plan](../extras/fixed_race/distill_hpo.py) paired seeds 208571–208576, all descended from the Spring student trained by uniform practice (74112). The [corrected replay](../extras/correction/ancestry.py) resolves both the parent and the teacher to that same corrected Living checkpoint. [Initialization](../extras/hpo/fit.py) copies the actor and its Gaussian exploration scale. The critic and optimizer start fresh. Each network has two tanh layers of 64 units. Both students receive the same terminal reward (consecutive legal clearances divided by three, plus one for a legal finish) on randomized 24 m courses. Eight lanes × 512 decisions form a rollout, with seven passes over eight minibatches, learning rate 0.0000045, γ = 0.998, λ = 0.995 and PPO clip width 0.18.

Only the student acts. The [update](../extras/fixed_race/interventions.py) feeds the frozen teacher and the student the same student-visited [413-feature observations](../extras/tier1/obstacles.py), including the 9.2 m preview and landing context. The loss adds β times [forward KL](../extras/correction/kl.py) from the parent's Gaussian to the student's before action clipping. β = 0 gives continued PPO. β = 0.5 discourages losing actions the parent would take. This differs from [the earlier Cat recovery study](../extras/tier1/refinement.py).

This experiment uses the policy's entropy return slot to carry the negative weighted divergence. With the optimizer's loss sign, the penalty is **+β KL(parent ‖ student)**. The teacher receives no privileged observations or gradients. The two arms use the same deployment rule. The selected β came from development comparisons and its optimality remains unknown.

Each continuation seed produces one PPO and one guided student. Both practise on 24 m courses. The first independent comparison uses 48 difficult 48 m cases repeated across pairs. The longer-budget comparison uses fresh ordinary and hard cases at both distances. [The evidence map](EVIDENCE.md#act-iv) separates keeping a success, gaining a success, and solving a distinct previously failed case. These are six continuation pairs from one parent.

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

## Which results belong together?

The [V4.1 map](EVIDENCE.md) identifies the exact panel behind every table and figure. The following distinctions matter for hurdles.

| Record | What was trained and judged? | How to use it |
| --- | --- | --- |
| Historical | Original policies and original judge, including the [Tier 1 study](../docs/rl-study/hurdle-test.md) | Preserve the original comparisons in their own edition. |
| Frozen reevaluation | Original checkpoint with corrected observations and judge, for example Spring in the challenge | Measures the existing athlete under that particular protocol. |
| Corrected replication | Reconstructed descendants trained and tested with the corrected implementation, including the Living comparison | Use matched cases and controls within this version. |

The [correction](../extras/correction/README.md) separates elapsed landing time from the capped policy clock and handles disqualifying falls at the correct physics step. New panels and repaired training histories can both affect outcomes. For example, the earlier document gives 25.0% against a learned rival and 187/180 shifted finishes for uniform/rival practice. V4.1 gives 63/288 (21.9%) and 189/171. These differences cannot isolate a training effect. The older classroom paper and the 32-page report provide historical and supplementary context respectively.

## Version and integrity checks

Record `git rev-parse HEAD` and `.venv/bin/python -m pip freeze` with a repeat. Inspect `git log --first-parent --oneline` for integrated changes. The corrected training implementation at `325ef8e` and evidence release at `07c9006` are in the history. Absolute paths in some older receipts identify archived inputs. The new checks read only clone-relative files. Older edition templates refer to release-local media, private logs or generated exports that are absent here. Use the V4.1 commands above for the GitHub submission. See [original study](../finals/REPRODUCE.md), [earlier Tier 1 instructions](../extras/tier1/COURSE.md) and [vendor changes](../extras/vendor/README.md).

### Historical preflights

Use a full clone and the CPU environment above. Historical verifiers intentionally reject changed sources. The two editions have different locks. Extract each into a new temporary directory, leaving the active checkout untouched. These commands need no training, private storage or changes to the historical hashes.

```bash
specialist="$(mktemp -d)"
git archive c0d8b0fbf71d3821ba514a54d7df893ec7d04490 | tar -x -C "$specialist"
(cd "$specialist" && sha256sum -c --quiet edition.sha256)
(cd "$specialist/extras" && python3 tools/verify.py --edition github)

tier1="$(mktemp -d)"
git archive 32df914a4895d6956b8d3333db94634c96ed110e | tar -x -C "$tier1"
interpreter="$PWD/.venv/bin/python"
(cd "$tier1" && OLYMPICS_PYTHON="$interpreter" OLYMPICS_STORAGE=local OLYMPICS_WORKSPACE="$tier1" ./extras/run -m tier1.replicate)
```

The specialist manifest and its GitHub verifier predate later changes to training, running and the optional PPO hook. The Tier 1 preflight checks its inherited athletes and decisions against source identities that predate the corrected Academy environment. The current `verify` command checks the current submission. Neither historical preflight attempts the later replication.

[Original code and media credits](../finals/CREDITS.md) · [Extension credits](../extras/CREDITS.md) · [Third-party sources and notices](../extras/vendor/SOURCES)
