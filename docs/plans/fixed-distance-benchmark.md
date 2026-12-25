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
