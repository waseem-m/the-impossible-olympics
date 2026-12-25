# Fixed-distance robustness benchmark

This prospective study measures legal completion and pace under generated spatial changes and hurdle geometry. The original fixed-duration HPO and Tier 1 results retain their original protocols. Fixed-distance results are a separate archive and use fresh scenario namespaces.

## Calibration and matching

For each candidate distance the same normalized section template is instantiated on the full course and simulated separately. The same reset key, policy, clock convention, ordered laws, and strengths are used across distances. A finish must traverse every section. Failed attempts retain the last legal progress and actual disturbance exposure. Cat running uses the audited support rule. The hurdle events reuse solid-bar geometry and legal clearance and landing adjudication.

The archive stores the policy roster, exact source registration hash, code revision, calibration receipts and selected distances, a validation shortlist, raw independent receipts, and presentation figures. Policies with incompatible observers or missing evidence are excluded from scoring and logged. This first pass screens archived families and available HPO checkpoint grids in stages.

## Reproduce

Use the tested project MuJoCo environment with the historical archives mounted. From the feature worktree:

```sh
export OLYMPICS_PYTHON=/absolute/path/to/project/.venv/bin/python
./extras/run -m unittest fixed_race.test_fixed
./extras/run -m fixed_race.study --workers 16 --hpo /absolute/path/to/hpo/artifacts/deadline-ppo-hpo-v1
./extras/run -m fixed_race.study --main-snapshot
```

The worker resumes immutable per-policy receipts and records simulator or adapter failures. The standard namespace is `fixed-distance-v1`. Use a new namespace for protocol revisions. Guard free Linux and shared storage separately. The first independent evaluation is for individual frozen policies. Experimental recipe claims require matched training seeds and a separate untouched evaluation.

## First training gate

The early frozen-policy validation and the separate calibration panel can admit a Biped hurdle geometry pilot before any independent result is opened. Horizon/Wide must lead the early historical anchors, finish at least 80% of ordinary validation races, and lose at least three finishes of 24 on hard calibration courses relative to ordinary. Three fresh paired seeds start from the same parent and compare familiar versus randomized courses at 1,572,864 and 3,145,728 additional decisions. The existing PPO recipe, scoring reward, bodies, frame timing and optimizer settings are held fixed. Exact continuation is checked in both arms. The final comparison uses disjoint starts from the later panel. The result concerns this refinement of this parent, with three independent continuation seeds.

Run `./extras/run -m fixed_race.coach /absolute/path/to/fixed-distance-v1 --preflight /absolute/scratch/path` to verify exact recovery. Then omit `--preflight` and use a dedicated six-slot service. The benchmark dispatcher reads its active slot limit from `OLYMPICS_EVAL_LIMIT_FILE`, if set. Reduce it to 10 while the pilot runs with the legacy HPO capped at four.

## Unattended adaptive follow-ups

The follow-up service runs separately from the frozen benchmark and geometry pilot in `followups/` of the same archive. It reads calibration, early validation, and intermediate geometry-pilot validation receipts. It never opens the existing independent or late pilot panels when deciding what to train.

| Candidate | Admission evidence and matched control |
|---|---|
| Checkpoint extension | At least two paired seeds improve on development, or later validation reverses an early deficit. Continue both existing arms with their optimizer, RNG and simulator state. |
| Warm PPO search | A competent historical Switch leaves a reliability gap. Test a lower learning rate against the existing settings. |
| Domain randomization | The switch specialist loses reliability on harder courses. Match the time schedule and training budget while varying physical strengths against fixed strengths. |
| Competence-based curriculum | Wide already clears ordinary courses and loses finishes on harder courses. Compare mastery-gated layouts with randomized practice from the start. |
| Terminal pace reward | A near-matched reliability comparator demonstrates meaningfully faster finishes. Add time credit only on legal finishes against the existing reward. |
| Previous-policy self-distillation | At least two randomized pilot continuations lose completion relative to their own frozen parent on the intermediate validation panel. Compare PPO plus ordinary forward KL with equal-compute zero-KL PPO and score the frozen parent as rollback. |
| Adversarial layouts | Wide has a hard-layout reliability deficit and the stored trained selectors pass their hashes. Reuse the Tier 1 approach-triggered challenger and match it to uniform selection from the same six geometries at that trigger. |
| Combined intervention | Both curriculum and pace show a benefit in the matched development endpoints. Use a four-arm factorial with both individual effects and the common control. |

Eligible candidates compete on observed opportunity divided by projected worker time. Each launched pilot uses three paired seeds, exact-resumption smoke tests, a scored common intermediate checkpoint, and a fixed endpoint. Prefer completed matched comparisons. Failed preflights get one retry and preserve their logs. Development results can unlock an extension or a combination. Independent panels are sealed separately and excluded from launch decisions. Self-distillation and adversarial training have no reserved slots. This initial automated backlog covers Biped runner and hurdle continuations; Cat and new learned opponents remain eligible research ideas outside these launch recipes.

```sh
./extras/run -m fixed_race.adaptive /absolute/path/to/fixed-distance-v1 --workers 10 --dry-run
./extras/run -m fixed_race.adaptive /absolute/path/to/fixed-distance-v1 --workers 10
```

## Revised primary and extended benchmarks

The `fixed-distance-v2` archive supersedes `fixed-distance-v1` as the primary benchmark. The first version remains a historical record. In this version the revised primary running caps are 40 seconds at 50 m Biped and 110 m Cat. The extended events use 100 m and 220 m at 80 seconds. Hurdles remain 24 m in 12 seconds with three bars and 80 m in 30 seconds with seven bars in primary. Extended hurdles use 48 m in 24 seconds with six bars and 160 m in 60 seconds with fourteen bars.

The extended course preserves its paired primary prefix and adds a second independently drawn module. Section lengths and strengths stay in the same absolute units. The expected number of running disturbances doubles while the per-metre density stays the same. The hurdle seam is one normal gap long. An extended hurdle finish requires every bar cleared, using the same collision, flight, and landing criteria. Remaining approach and runout can differ at the seam. Both lengths share reset keys and use native policy clocks with their original bounds. Clock saturation on long races is part of the frozen deployment being evaluated.

Primary and extended have separate calibrated cards, raw receipts, report directories, frontiers, and degradation plots. `matched-length-comparison.json` pairs policies over the same reset, tier, and first module and reports completion changes and pace on joint finishes. Calibration distinguishes late legal finishes recovered by the new timeout from athletes still progressing at the new limit. New follow-up admissions use revised primary validation. Earlier admitted blocks keep their original scoring contract.

```sh
./extras/run -m fixed_race.benchmarks --v1 /absolute/path/to/fixed-distance-v1 --hpo /absolute/path/to/deadline-ppo-hpo-v1 --workers 6
./extras/run -m fixed_race.benchmarks --snapshot
```
