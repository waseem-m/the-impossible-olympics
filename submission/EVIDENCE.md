# V4.1 evidence map

[Authoritative course report](../docs/reports/Impossible_Olympics_Report_20p.pdf) · [Setup and training](README.md) · [Supplementary reading](../docs/reports/Impossible_Olympics_Report_32p.pdf)

From the repository root, run **`python3 submission/check_results.py`** or **`./submission/run check`** offline. Both verify the [file digests](evidence/records.sha256) and compute the results below. **`./submission/run verify`** adds actual simulator inputs, the original NumPy interval calculation, tests and four frozen-policy exhibitions. **`./submission/run train --full`** retrains the original PPO comparison from random initialization. Other methods have [individual commands](README.md#repeat-the-cat-algorithm-comparison).

## What each check establishes

**Check** means arithmetic on archived evidence. **Verify** adds execution of the indicated implementation. **Train** means an end-to-end repeat is available for that comparison. **Replay** uses saved movement. None of the repeated starts counts as a new training seed.

| Item | Source | Procedure and expected check |
| --- | --- | --- |
| Table 1 | [Running](../extras/tier1/lane.py) and [hurdle](../extras/tier1/obstacles.py) environments | Verify [input and action shapes](interfaces.py) at reset. Cat/Biped running 21 each, Vault 73, Spring 413. Six motor commands each. |
| Table 2 | [Algorithm seeds](../finals/generated/tables/algorithm_seed.csv), [PPO controls](../finals/generated/tables/components_seed.csv) | Check and train. At 512 rounds PPO averages 40.68 ± 3.25 m. |
| Table 3 | [PPO controls](../finals/generated/tables/components_seed.csv) | Check and train. One pass and λ = 0 or 1 each trail the reference in five of five pairs. |
| Table 4 | [Reward seeds](../finals/generated/tables/credit_seed.csv) | Check eight matched triplets. Upright credit gains 1.27 m over distance training. |
| Table 5 | [Timed Cat packet](../extras/tier1/evidence/scores/cat-running.json.gz) | Check means and strict wins of 1,004, 258 and 178 over 1,440 matches. |
| Table 6 | [Spring and students](evidence/supplement/spring.csv), [practice episodes](evidence/supplement/spring_practice.csv) | Check all three test panels and both subsets of shifted courses. |
| Table 7 | [Wide pilot](evidence/controls/wide_pilot.csv) | Check six students against one frozen 46/48 reference. Validation only. |
| Table 8 | [Living cases](evidence/supplement/living.csv) | Check repeated retained, lost and new successes at 6,291,456 decisions. |
| Table 9 | [Living cases](evidence/supplement/living.csv) | Check the four longer-budget panels and each net difference at 12,582,912 decisions. |
| Table 10 | [Final races](evidence/endpoints/final.csv) | Check Mix2-C against Mix2 at 24 and 48 m. Match gains, losses, joint speeds and failure types. |
| Table 11 | [Final races](evidence/endpoints/final.csv), [confirmation totals](../docs/rl-study/corrected-replication/Final-confirmation.csv) | Check both references. Verify the original 97.5% paired intervals against Living. |
| Figure 1 | [Algorithm seeds](../finals/generated/tables/algorithm_seed.csv) | Check all four curves at rounds 0, 64, 128, 256, 384 and 512. Train repeats the endpoint evaluation only. |
| Figure 2 | [Atlas motion](evidence/controls/atlas.csv), [original film](../finals/stadium/video/loophole.mp4) | Replay and check the 256 commands. The published crops are visual illustrations. |
| Figure 3 | [Timed Cat packet](../extras/tier1/evidence/scores/cat-running.json.gz) | Check both paths at 11, 13, 18 and 20 s, including 3.94 cm net progress in the final seven seconds. |
| Figure 4 | [Hard fixed-distance counts](evidence/controls/cat_hard.csv) | Check three seeds per schedule. A [different panel](evidence/controls/cat_example.csv) supports the preceding 110 m example. |
| Figure 5 | [Living cases](evidence/supplement/living.csv) | Check all six paired finish counts on 48 hard 48 m starts. |
| Figure 6 | [Living cases](evidence/supplement/living.csv) | Check ordinary 48 m retention 262 → 288 and new successes 130 → 105. |
| Figure 7 | [Spacing outcomes](evidence/spacing/matched.csv) | Check both series at 11 positions × 24 matched starts. |

## How to read the records

The [manifest](evidence/records.sha256) uses repository-relative paths. Check it independently with `sha256sum -c submission/evidence/records.sha256`. The compact CSVs preserve V4.1 values. The 13 CSVs under `evidence/` total 294,922 bytes. Where the same data were already tracked, the checker reads the original table or packet. Newly extracted motion, illustrative races and frozen validation rows are described below. [Supplement sources](evidence/supplement/sources.csv) and [spacing sources](evidence/spacing/sources.csv) preserve the original logical identifiers and hashes. The checker verifies the Git-resident inputs. The external raw receipts were compared during preparation and remain in the research archive.

Counts, seed sets and keys must agree exactly. Compute differences **before** rounding. Floating-point references use absolute tolerance 10⁻¹² for the checked means and paired effects. Display rounding varies by unit. A change of 0.01 in a completion fraction is one percentage point. The reported training spread is the sample standard deviation across seeds. The scenario intervals in Table 11 describe fixed policies.

## Act I

[Learning checks](learning_results.py) group by method, round and training seed. Each score weights fixed and changing physics equally despite the four versus six tracks. Seeds 60017, 60033, 60049, 60065 and 60081 each supply one score. The PPO reference appears twice in the source tables and is counted once. Uppercase TD is the actor–critic baseline. Lowercase td denotes PPO with λ = 0. The wider clip is an extra control.

Atlas is one **selected** demonstration, training seed 40091, ice start 88401. The [capture](../finals/stadium/sideshow.py) stored five physics substeps per command. The extract contains only the initial position and pitch and the two coordinates after each command, taken from the second lane at indices 0, 5, …, 1280. The original motion file `stadium/cache/loophole.npz` in the Cat study has SHA-256 `da572b15a0bdcd5aa22dd322601981d589d3737f9fd30395560230c3e6f8314c`. The [scoring rule](../finals/credit.py) retains negative progress but removes positive progress when the cosine of the post-action torso pitch is negative. The score changes from 62.37 to 0.38 m on the same trajectory.

The separate [reward study](../finals/design/CREDIT_TRIAL.md) uses eight fresh seeds 75217 + 41i for i = 0…7, with three objectives per seed. Recompute overall upright credit from fixed and switching families and compare the matched seeds. Two editorial details matter for V4.1. On page 6 the unrounded PPO difference gives **16.67 m** at two decimals. On page 7 the mean gain and **6/8** positive pairs meet two criteria. Inverted time fell by **0.088 s**, short of 0.25 s, so the combined criterion failed.

## Act II

[Physics checks](physics.py) apply three distinct protocols.

- **Timed study.** In the original ordinary final packet, match training seed, event, reset key, state digest, onset and scheduled exposure. Each of three seeds (101, 67112, 67129) ran five switching events on keys 6230000–6230095 for 20 s. A win requires strictly greater distance than both rivals. The Figure 3 trace is seed 101, key 6230006. Its uninterrupted Earth counterpart was sampled at the same times. Both start at zero relative displacement.
- **Single pair.** The [corrected v2 evaluation](../extras/correction/events.py) provided the 64 hard cases at 110 m for seed 67112, keys 2131601160–2131601223. The extract joins Earth (T1) and switching (T6) by key, initial state, physics and section plan before computing joint speeds. Under `native/events/v2/independent/cat-running/primary`, the two receipt SHA-256 values were `b2049c62055cd049542839c0a41332d85d9f18786faba77dc6b70a9a225a3b86` and `97211abec20dc74a14e1f851f80163912c0f885f162339a2085bdc97d7216849`. Earth finished 33, fell 16 times and timed out 15 times. T6 finished all 64. Earth ran faster on 28 of 33 joint finishes.
- **Supplementary matched evaluation · Tier 1 Cat · hard primary and extended · V4.1.** The 18 cells came from presentation summary block 41 (zero-based), checked against registered receipts and identical starts, physics and sections. Registration SHA-256 `de8ffc06284fbc76e989c56be50e783e3fa3ccdb5ada211d4cdd7cb734e14b75`. Three seeds × 64 starts per distance yield 192 attempts per schedule. Earth, static (T5) and dynamic (T6) finished 97/143/147 at 110 m and 40/110/117 at 220 m. T6 minus T5 by seed was −21/+16/+9 and −28/+27/+8. This panel is disjoint from the single pair above. Only per-seed counts are needed for Figure 4. They cannot recover paired speeds.

## Act III

[Hurdle checks](hurdles.py) separate a frozen-policy challenge from training students. The historical [Vault packet](../extras/tier1/evidence/scores/cat-living.json.gz) uses the same 96 starts per height condition. The finish total stayed at 62 but 23 outcomes changed in each direction. Corrected Spring went from 87/96 to 87/96 with taller bars and 62/96 after shifting the middle one.

- [Challenge](evidence/controls/spring_challenge.csv) joins `ancestry/tier/challenge.json` and eight test shards listed in `ancestry/tier/bank/test.json`. Keys 2131401000–2131401095 each have six possible orders and a shared approach. The three rival fits (74111–74113) faced one Spring. Orders index lexicographic permutations of 12, 22, 32 cm. For each fit sum the choice frequency of each order times its finish rate over the 96 starts. Reassignment preserves the frequencies and gives **96.6875 expected** finishes across the fits, against 123 fixed and 63 learned.
- [Student tests](evidence/supplement/spring.csv) join the corrected parent and nine students from `ancestry/tier/final` on panel, key (2131400000–2131400095) and start. Each student received 98,304 decisions. Spacing outcomes were 175/189/171 per 288 (ordinary/uniform/adversarial practice). At 13.5 m they were 63/55/79 per 144 and at 12.5 m, 112/134/92. The split is exploratory. Reset keys and height orders differ, so spacing alone cannot explain the contrast.
- [Practice](evidence/supplement/spring_practice.csv) uses the six varied-practice `ancestry/tier/motor/*/episodes.csv` logs, keyed by seed, method and episode. Adversarial practice used ascending heights in 199/337 completed episodes versus 51/347 for uniform practice. Equal decision budgets can yield different episode counts.
- [Wide](evidence/controls/wide_pilot.csv) uses the seven arm counts in the original `fixed-distance-v1/geometry-pilot/summary-1572864.json` (SHA-256 `a8ecfa86526234bbbe7bd7b3cf3b667da2c05fc87a93ce963364d85045942f2f`). Seeds 207731–207733 each trained for 1,572,864 more decisions. All arms shared 48 validation starts. The frozen reference is counted once.

## Act IV

[Distillation checks](distillation.py) use [336 Living cases](evidence/supplement/living.csv), each joining the same parent and six student pairs. The [method and seeds](README.md#how-living-learns-from-its-frozen-parent) define the comparison. Each source label in the supplement index resolves via `native/earlier-complete.json` to an evaluation receipt. We checked 4,368 outcome flags against 39 source packets. Match distance, budget, tier, key, state, physics and layout before testing the parent’s verdict.

At 6,291,456 additional decisions, Living finished 29 of 48 hard 48 m starts. Repeating this comparison for six seed pairs gives 174 previous successes and 114 previous failures per arm. Continued PPO retained 55, lost 119 and added 46. Guided PPO retained 132, lost 42 and added 60. Every pair favoured guidance on retention. **Both methods solved 18 of the 19 missed cases at least once.** A repeated success on the same start is another successful attempt, without adding another distinct case. The retention difference accounts for 77 of 91 extra finishes (84.6%).

At 12,582,912 decisions, a different panel supplied 96 ordinary and 48 hard starts per distance. On ordinary 48 m starts the changes were +26 retained and −25 new. On ordinary 24 m starts they were −1 and −33. The two budgets used separate cases, so differences between panels cannot isolate the effect of duration.

## Act V

[Figure 7](evidence/spacing/matched.csv) matches the same 24 starts and height orders across 11 middle positions, with the other bars at 6 and 20 m. The physics digests must match within each pair. The [48 source records](evidence/spacing/sources.csv) identify Living and Fast Living under `common/races/gap0-{0..23}/1`. All 264 matched cases are repeated evaluations of two frozen policies. At 13.5 m Fast Living finished 17 versus Living’s 4. This was its only advantage on this grid.

The [selector](../extras/correction/studies.py) uses validation only. The Final validation rows in [trajectory.csv](../docs/rl-study/corrected-replication/trajectory.csv) cover eight configurations × three seeds × seven ages. [validation.csv](evidence/endpoints/validation.csv) adds the missing frozen Living reference and Mix1, Mix2 and Mix3 blends. These are aggregates from 8 sealed validation receipts under `scientific-correction-v2/common/races/validation/{1,2}/`. Each policy/distance has 32 nominal, 96 ordinary and 48 hard starts. Pace is mean speed over finishers. The 344 validation receipts matched the locked selection inputs and common conditions before export.

Across both distances, a candidate must reach at least Living’s nominal and ordinary rates minus five percentage points and 97% of its ordinary finisher speed. Rank by eligibility, then the worse of the two distances for hard rate, ordinary rate and ordinary speed, in that order. The checker recovers 37 eligible policies among 171, the nominee Mix2-C at seed 209102 and 12,582,912 decisions, and all 24 [career decisions](../docs/rl-study/corrected-replication/Final-selection.csv) including five fallbacks to the career's own parent.

[final.csv](evidence/endpoints/final.csv) contains Living, Mix2 and Mix2-C side by side. The 18 sealed `studies/Final/races/fresh{0,1,2}/{1,2}/` receipts matched on reset key, tier, start, layout, physics and distance before export. Times and failure codes were verified against every non-nominal record. The extract keeps the shared key and outcomes. The original states, layouts, raw receipts and nominal rows remain external. Match on block, metres, tier and key. Each block contributes 96 ordinary and 48 hard starts per distance. Within a panel, compute speed change as mean(candidate metres/time − reference metres/time) on their **joint** finishes. The two references give different subsets.

`./submission/run verify` invokes the [original interval code](../extras/fixed_race/report.py) with NumPy 2.3.1. For each 48 m tier, pool all three blocks in ascending key order. Subtract Living's legal finish indicator from Mix2-C's within each case, including zeros. For each panel, `default_rng(648)` draws 2,000 samples with replacement of the original sample size. The linear 1.25% and 98.75% quantiles of the sample means yield the 97.5% component intervals. Multiply by 100 for percentage points. Ordinary [+15.9722, +29.5139], hard [−15.9722, +9.7309]. Both reproduce the sealed verdict. These intervals quantify scenario uncertainty for the two frozen policies. They cannot establish reproducibility across training seeds.

## Limits of the release

[The analysis](final_evidence.py) recomputes the published point estimates and selection outcomes. Matched speed uses joint finishers. A marginal mean instead uses every finisher of one policy. In particular, 43 of Mix2-C’s 53 hard 48 m failures were contacts. A 22.6 percentage point ordinary gain over Living and an inconclusive hard result support different conclusions.

The clone supports the original Cat comparison training, frozen exhibitions and arithmetic above. It does not contain the complete later checkpoints, optimization histories, calibration and development sweeps, full per-race validation archive or every auxiliary diagnostic in the narrative. Some extracts already join the original states and layouts. Their historical alignment was checked during export. The public checks verify keys, outcomes and digests at the resolution supplied. A digest preserves file identity and cannot independently prove the experiment was performed correctly.
