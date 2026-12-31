# Critic Capacity III · Do wider critics help a fast hurdler?

Two 256×256 value networks complete the width comparison for Fast Living and Living2. Each has three continuations. The value network helps PPO learn. The race itself uses the actor. This exploratory follow-up was chosen after observing reversals in [Critic Capacity II](../critic_depth/README.md). The [first investigation](../critic_study/README.md) and its negative extension decision remain separate.

| Frozen actor | Practice | Reused widths | Additional width |
|---|---|---|---|
| Fast Living · 208041 at 12,582,912 | B, ordinary and hard | 64, 128 | 256 |
| Living2 · 208042 at 6,291,456 | C, enriched hard spacing | 64, 128 | 256 |
| Mix2 · interpolation | C | 64, 128, 256 | — |

## Frozen design

- Compare 256 against 128 at 25,165,824 continuation decisions for Fast Living and Living2 on ordinary 24 m and 48 m races. Report both distances and all three paired seeds 209101–209103. Secondary contrasts use 64, hard and nominal courses, Mix2, duration and selected checkpoints.
- Restore each original 413-input 64×64 tanh actor, including its Gaussian log scales. Initialize fresh value layers and Adam. Override only the critic width in the matched job. Keep eight lanes of 512 steps, four lanes per distance, seven epochs, minibatch 512, effective learning rate 0.0000045, clip 0.18, value weight 0.5, global gradient limit 0.5, entropy 0, no observation or advantage normalization, discount 1 and GAE 0.995. Preserve the terminal fraction of hurdles cleared plus one and 0.10 times unused time fraction on legal completion. No teacher.
- All six careers run through 6,144 updates. Save at 393,216, 786,432, 1,179,648, 1,572,864, 3,145,728, 6,291,456, 12,582,912 and every 1,572,864 thereafter through 25,165,824. New training totals 150,994,944 decisions plus 528,482,304 reused. Parent practice is inherited separately. No early selection or pruning.
- Before training each seed, compare inherited tensors, the full first sampled rollout and the first two control updates. Compare uninterrupted and split execution including optimizer, RNG and physics. Per proof, two sampled rollouts and six learning updates cost 32,768 decisions outside the careers. The 16 noisy value probes per new checkpoint use the same diagnostic scenarios as before.
- Official deterministic evaluation uses the original independent judge. Three legal hurdles over 24 m within 12 s and six over 48 m within 24 s. Keep nominal, ordinary and hard results separate. Development uses 12/36/24 scenarios and validation uses 32/96/48 per distance. The 90 new checkpoints need 44,640 races and 1,440 diagnostic episodes. Archived policies, predictions and scenario receipts are verified. Reuse no prior independent scores.
- Choose one checkpoint per seed on validation alone. Prefer parent retention on both distances with at least 20 joint ordinary finishes, at most 5 points ordinary or nominal completion loss and at most 3% paired pace loss. Rank by minimum hard completion, minimum ordinary completion and minimum successful speed across distances, then earliest age. Each width has 45 chances per parent. Reproduce the previous study's saved choices.
- Seal the complete previous field including Mix2-B and the 12.58M, 25.17M and selected checkpoints of every career, once per identity. Do this before fresh scoring. Run three matched blocks of 32 nominal, 96 ordinary and 48 hard scenarios per distance, starting at 2,130,000,000 with block stride 1,000 and second-module offset 15,000,000. Each unique competitor races 1,056 times. No reselection after locking.
- Compare completion over every attempt and pace on joint finishes. Require 20 joint finishes. Use paired 97.5% scenario intervals and the existing Holm-adjusted tests. A supported positive lower bound on ordinary completion must preserve pace within 3%, or a supported pace gain must preserve completion within 5 points. Preserve nominal completion within 5 points. A hard loss of at least 10 points or an upper bound below −5 points triggers a warning and blocks promotion. Report strict gains and descriptive frontier shifts separately. A champion must survive the conservative all-pairs guard against every other locked entrant on both distances.
- Measure the change from 12.58M to 25.17M for each width minus the corresponding change for its narrower control. Speed uses at least 20 four-way joint finishes. Report completion AUC including the frozen starting point, maximum drawdown, loss from peak, final-four variability and late recovery. Better retention can beat a deteriorating control without surpassing the parent. Three continuation seeds per related actor cannot establish general algorithm superiority. The two practice distributions confound parent comparisons. Shared gradient clipping couples the actor and critic, and their on-policy prediction errors use different states.

## Reproduction on the research host

Keep the original workspace, shared archive and worktrees. From this branch's extras directory run

```bash
export OLYMPICS_PYTHON="$(realpath -s ../../.venv/bin/python)"
export OLYMPICS_WORKER_LIMIT=21 OLYMPICS_RESERVE_GIB=20
./run -m unittest critic_matrix.test_matrix critic_depth.test_depth critic_study.test_study fixed_race.test_worker_capacity finish_line.test_final
bash critic_matrix/service.sh
systemctl --user status impossible-olympics-matrix.service
```

The deployment uses the same limit setting as the existing generic and depth services. The current owner has exclusive priority until it publishes completion and releases the gate. The new dispatcher requests only available work, runs each career independently, and allows generic PPO to fill the rest of 21 slots. It requests a checkpoint-safe generic drain if shared headroom falls below the two campaigns' projected needs. Both floors remain 20 GiB. December 31 limits remain 06:30 for training and 08:30 for evaluation, Israel time.

The service checks increasing decision counts and the matching checkpoint SHA. It warns after 5 minutes, inspects process and recovery status after 10, then replaces only a stalled worker after 15 minutes of active training without verified progress. Deliberate pauses do not count. Non-training jobs retain the two-hour limit. Three failures quarantine a task. Recovery uses atomic markers and the latest valid training packet. Never delete locks to reroute a study.

The shared evidence namespace is `critic-matrix-v1`. Local status, time logs and figures are in `rl-matrix-local` under the workspace root. After a matched age, refresh from the same environment with `./run -m critic_matrix.report`. Development and validation plots are independent. Confirmation contains only locked points and contrasts. The mixed-panel gap plot compares the same selected checkpoints. An automated receipt test checks the 22.02M Mix2-256 ordinary and hard totals on both non-test panels. A reporting failure cannot stop the training queue. Check the final completion manifest and publication receipt before citing results.
