# Reading the evidence

All paths are relative to the Research directory. Everything under `generated/tables` is a derived CSV. Each gallery figure links to its own tables. Read CSV columns such as `track` and `order` as strings to preserve leading zeroes. Use full precision for calculations. Examples here are rounded in metres.

The [report index](generated/tables/report_values.csv) maps selected numerical claims to report pages, source columns, filters, number of rows, operations and rounding. Negative gaps sometimes appear as a positive number of metres behind. Read the signed value in the index. The automated check confirms the rounded magnitude on the printed page. It cannot determine whether the surrounding sentence interprets it correctly.

## An entire comparison by hand

Rebuild this example with `bash tools/reproduce.sh replay` in Research after installing the simulator. The [independent replay](tools/replay.py) reads the body XML and three linear layers of each frozen actor. It creates a new trajectory directly in MuJoCo from each reset, including every handoff. It checks state and action hashes, donor snapshots and all time cuts. It never restores a state to get an off-diagonal result.

Take the first training trio, first test start and first altered world. Filter [races](evidence/analysis/40011/races.csv) to start 222000 and camps A and J. The change begins after 66 decisions (3.30 s) and ends after 160 (8.00 s). Atlas trained in one world per race. Jolt could switch worlds while practising. Positive gaps favour Jolt.

| Script | Conditions | Atlas | Jolt | Jolt − Atlas |
|---|---|---:|---:|---:|
| 000 | Earth throughout | 60.363 | 49.351 | −11.012 |
| 111 | Moon throughout | 47.381 | 42.438 | −4.943 |
| 010 | Earth → Moon → Earth | 51.151 | 32.282 | −18.869 |
| 101 | Moon → Earth → Moon | 49.329 | 46.061 | −3.268 |

**Which practice wins the ordinary surprise race?** The gap P on 010 is −18.869 m. Atlas wins. Across 010 and 101 together, at every instant one race is on Earth and one on the Moon. The two fixed races provide the same time in each world.

**Does switching alter the gap?** Average the two changing gaps to obtain W = −11.069 m. Average the two fixed gaps to obtain G = −7.977 m. The difference T = W − G is −3.091 m. Starting on Earth gives Tᴇ = −7.857 m, starting on the Moon gives Tₓ = +1.675 m. The mean of these two changes equals T. The direction matters.

**What happens after gravity returns?** On 010, Atlas goes from 32.739 to 39.697 m in the next two seconds, a gain of 6.958 m. Jolt goes from 29.656 to 32.282 m, a gain of 2.626 m. The incremental Jolt–Atlas gap is −4.332 m. Subtracting only their cumulative positions at 10 s would include the deficit already present at 8 s.

**Which part of the gap comes from the policy at the switch?** At 3.30 s make two independent copies of each incoming physical state for each recipient policy. One continues on Earth. The other experiences the Moon interval. The [handoff rows](generated/tables/handoffs.csv) give travel after the handoff. This is why the first entry below differs from the 60.363 m full race.

| Donor → controller | Unchanged | Disturbed | Disturbed − unchanged, called F |
|---|---:|---:|---:|
| Atlas → Atlas | 50.131 | 40.919 | −9.212 |
| Atlas → Jolt | 39.690 | 43.190 | +3.500 |
| Jolt → Atlas | 47.165 | 40.422 | −6.743 |
| Jolt → Jolt | 40.600 | 23.531 | −17.069 |

Read the first letter as the state donor and the second as the receiving controller. Holding Atlas's state fixed, the controller contrast F(A,J) − F(A,A) is +12.712 m. Holding Jolt's state fixed, F(J,J) − F(J,A) is −10.325 m. Their average Cᴇ is +1.193 m. Averaging the two within-controller state changes gives Sᴇ = −9.050 m. Their sum recovers Tᴇ, up to displayed rounding. The two controller effects have opposite signs. The symmetric split averages them. It does not identify a universal best controller or a single causal body feature.

Repeat with the Moon as the starting world. Cₓ and Sₓ are +9.365 m and −7.690 m. Average directions to get C = +5.279 m and S = −8.370 m, whose sum is −3.091 m. These values are for one start of one trained pair. They illustrate why the full analysis averages over all starts and trained pairs. See the [first block](generated/tables/blocks.csv) at `seed=40011, start=222000, event=Moon, cut=finish`.

## Experimental units and symbols

* `seed` identifies a training initialization and aligned randomness. The primary analysis averages starts and worlds **within each pair first**, then treats the eight trained pairs equally. The separate motor replication has 16 new pairs. No confidence claim treats the many simulated branches as independent policy-training results.
* `start` identifies a reset. The onset and restoration indices are `a` and `b`. At a boundary, physics updates before the policy observes and chooses the next action. For three digits, the middle world applies to decisions a through b−1. The four-digit Medley has 64 decisions per world. World codes are 0 Earth, 1 Moon, 2 Butter and 3 Sleepy. Camps use B for Blitz, A for Atlas and J for Jolt.
* `initial` is the cumulative distance at a+40, `end_change` at b, `post` at b+40 and `finish` at step 256. `recovery` is post minus end_change. The 40-decision window lasts two seconds. Natural races use displacement from reset. Handoff distances in the branch files are relative to a. Apply the same time cut to both sides of a contrast.
* `u` is the initial world and `x` the altered-world code in branch records. `donor` is the controller up to a. `controller` takes over at a. `change` distinguishes the changing and unchanged continuations. A trajectory digest covers the measured state history and a command digest covers actions. `snapshot` identifies the saved incoming state. The off-diagonal direction is validated by a second run from reset. Transposing the two off-diagonal cells could preserve the arithmetic identities while mislabelling the mechanisms.
* C averages F(A,J) − F(A,A) and F(J,J) − F(J,A). S averages F(J,A) − F(A,A) and F(J,J) − F(A,J). The interaction I = F(J,J) + F(A,A) − F(A,J) − F(J,A). C + S = F(J,J) − F(A,A). The split allocates half the interaction to each term. A positive C describes **differential sensitivity**. Check the common-state gaps under each condition before concluding that one controller goes farther.
* `sd` in outcome summaries is the sample standard deviation. `positive`, `negative` and `zero` count the signs. `loo_min` and `loo_max` are the extremes of the means after deleting one training seed at a time. These are sensitivity summaries. They give no confidence level.
* Contact diagnostics in the research race tables sample the final simulator substep of each 50 ms decision. `air_s` means both feet off the ground. Another body part can still touch. `drag_s` means head or torso contact. `inverted_s` measures samples with cos(pitch) < 0. `rear` and `front` in the race records count contact onsets. In the pre-change state rows they are contact indicators. `bounded` is the fraction of command components at a motor limit. Use `stadium/measurements.csv` for the higher-rate **single filmed** comparisons.

## Find a result

| Question | Derived files in `generated/tables/` | Underlying evidence or procedure |
|---|---|---|
| What was selected? | `training`, `validation_curve_seed`, `compute`, `ledger` | `evidence/{grid,advance,screen}/` contains trials, ranking, audit and choice. Each learner folder contains settings, per-update diagnostics and weights. |
| What happened on the track? | `paired`, `blocks`, `seed_event`, `contrasts`, `sensitivity`, `meets`, `medals` | `evidence/analysis/<seed>/races.csv`, rules in `rules.py`. A five-event championship always distributes 30 points. |
| Did the incoming state matter? | `handoffs`, `cells_seed`, `directions_seed`, `absolute` | Same directory, `forks.csv`, `effects.csv`, `snapshots.npz`, `verified.json`. One saved state per unique donor/start/initial world. |
| Did the motor pattern repeat? | `repeat_motor`, `repeat_pairs`, `repeat_estimates` | `design/motor.json` and `evidence/replication/`. Compare with the discovery group separately. |
| Did the difference follow policies or starts? | `bank_check`, `bank_cells`, `bank_pairs` | Independent-policy rerun on reused starts in `evidence/banks/`. The [design](design/BANK_CHECK.md) keeps both cohorts separate. |
| Why PPO and how much exploration? | `one_decision`, `policy_ratio`, `algorithm_seed`, `cadence_seed`, `components_seed`, `mc_extended_test`, `noise_seed`, `variance_seed` | One historical pilot example. The separate method comparison uses fixed versus changing scores with equal weight. Variance uses common sampled trajectories at a frozen policy. |
| Is high speed always a good gait? | `posture_seed`, `credit_seed`, `credit_spread`, `grip` | `design/POSTURE.md`, `design/CREDIT_TRIAL.md`, `design/FOOT_GRIP.md`. The inverted case was chosen after seeing results. |
| Can a biped finish? | `walker_test`, `reliability`, `walker_transfer`, `stride` | `evidence/walk/selected.json` fixes the list. `test/results.csv` uses 100 starts per policy. `reliability/races.csv` has a separate 500 and 200 paired stress runs. `stride.csv` uses only the film start. |
| What changes with 20–100 s? | `endurance_curve`, `endurance_seed`, `lengths` | The 20-second cat training and 20-start clock comparison remain outside the controlled 12.8-second study. See `evidence/lengths/lanes.csv`. |

The [paired training rerun](design/WALKER_REPLICATION.md) uses `walker_forks.csv`. Each row corresponds to a new parent at 1,024 rounds and two fixed 480-round continuations. Finish and goal columns are counts per 100 attempts. A difference is the lower-rate count or mean distance minus the constant-rate result for that seed. The individual races are in `evidence/walk/replication/review/results.csv`. The continuation folders include a hash of each first-rollout buffer array from before the first update.

The ledger counts distinct training segments. For a continuation it counts only additional actions, while identifying the earlier work. Round budgets differ between race, walker and endurance runs. Timing reflects the actual shared machine. Simulation substeps, post-training evaluations and figure production are excluded from the training totals.
