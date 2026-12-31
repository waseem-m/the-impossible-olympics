# Deadline PPO campaign

The main research package is due at noon Israel time on 27 December 2026. Work closes at 08:30 Israel time on 31 December. A feasible block includes paired controls, a meaningful endpoint and time to score. The registered backlog is designed to outlast the window.

## Registered comparisons

The initial warm blocks tune learning rate and advantage normalization around Switch, and learning rate and GAE around Wide. The fresh blocks cross common recipes with T5/T6 and Academy Direct/Progressive. Opposite methods receive the same settings, seeds and decisions. Original practice schedules are indexed by absolute age and do not compress when compared at an intermediate checkpoint. Longer Academy budgets extend the original schedule with full races. Switch keeps the same gated authority and uniform timing. Wide keeps the native actor and exploration scale, starts with a new critic and Adam, and uses full starts and sparse independent legality credit.

The first crossed fresh blocks test recipe packages. Follow-ups isolate the factors, normalize fresh T6 proprioception, or widen only the 64-feature Academy critic. Joint Sobol proposals vary rate, schedule, discount, GAE, normalization, ratio clipping, entropy, minibatches and reuse at fixed collector size. Low-priority registered probes extend rollout length, exploration scale, critic coefficient, gradient cap, fresh actor width and activation, including selected interaction blocks. The registration stores the domains, unmodified native recipes, 48 initial proposals per family and the reproducible continuation sequence.

Early scores measure learning. Every admitted recipe is assigned a matched substantive endpoint. Optional longer blocks preserve the default and original seed pairs. The runner protects one quarter of training slots for unexplored methods or settings. The baseline and the two paired teaching methods stay in every relevant Sobol cohort. If an initial cohort is completed, the next generated cohort stays available regardless of whether optimizer diagnostics have triggered a targeted probe.

## Evidence

Running scores cover Earth, the single disturbances and both Medley orders. Earth is a retention diagnostic. Hurdle scoring uses unassisted starts and independent legal grading, including the shifted panels and joint-finisher pace. Reserved stress starts change intervention timing, severity or hurdle layouts. Development scores drive nominations. A single eligible athlete can qualify. Validation chooses an age from the scored common grid. The runner seals the checkpoint and comparator hashes before independent scoring. Recipe confirmation uses an independent set of six paired training seeds. Only fixed endpoint results support recipe-level comparisons; repeated physical starts remain within each seed. The export includes per-seed testing, independent panels, method-by-recipe comparisons, retained checkpoints, storage headroom, worker time and competing treatments.

## Operate locally

From the worktree root, set `OLYMPICS_PYTHON` to the absolute path of the tested environment. Keep the following output paths outside the Git worktree or in the designated shared artifact store.

1. Run `./extras/run -m hpo.preflight /absolute/local/control-directory`. Preflight checks simulator state, observations, optimizer, RNG and tensor equality across an interrupted continuation. It times aggregate throughput at four, eight and twelve workers. The local receipt contains the selected safe worker count.
2. Run `./extras/run -m hpo.runner --local /absolute/local/control-directory --workers N` under a persistent local user service. Use the worker count in that receipt. Restart the same revision, environment and namespace to recover. The service holds one writer lock and uses immutable per-checkpoint receipts plus two alternating recent recovery files. A failed attempt gets one replay from verified state.
3. Read `LATEST.md` and `status.json` in the local directory. The shared location contains registration, task snapshots, resumption states, raw scoring and reports. The service produces timestamped interim reports at completed blocks or six-hour intervals, `reports/main/` on December 27 and `reports/final/` at cutoff. Stop the user service to pause manually. Restarting reads the same queue. Automatic restart after process failure is allowed, and the service exits successfully at the deadline.

Admission estimates use observed decision rates and worker waves. The service uses the configured operational floors (20 GiB on each partition for this campaign), with extra space for active checkpoint writes. Resource pressure pauses new dispatch and live collectors checkpoint at their next update. Four hours before the main package and two before the hard cutoff are reserved for scoring. A study remains partial if its matched endpoint cannot be completed.

Use `./extras/run -m unittest hpo.test_campaign overnight.test_review_evidence tier1.test_motion` for the focused checks. Existing evidence, worktrees and locked Tier 1 panels remain outside the campaign. Tier 2 is deferred.
