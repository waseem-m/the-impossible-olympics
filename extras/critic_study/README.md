# Does critic capacity improve a competent hurdler?

An exploratory continuation study after the final robustness campaign. The critic estimates future return during training. Only the actor runs the official race. A better predictor may improve the actor's updates, but larger critic gradients can also change how much the joint gradient clip scales down the actor.

The motivating observation is a decline on hard 48 m development starts. With Mix2-C and a 64-wide critic the three seeds went from 14, 10 and 14 finishes out of 24 each at 6,291,456 decisions to 10, 4 and 7 at 12,582,912. Beating that endpoint could mean less damage to an inherited skill. The frozen actor and the best equally selected 64-wide checkpoint are essential comparisons.

## Frozen design

| Initial actor | Practice distribution | Fresh critic hidden layers | Role |
|---|---|---|---|
| Mix2 | C, enriched spacing | 64×64, 128×128, 256×256 | Principal 128 vs 64, exploratory 256 |
| Fast Living | B, ordinary and hard spacing | 64×64, 128×128 | Faster parent |
| Living2 | C, enriched spacing | 64×64, 128×128 | Additional parent |

Mix2 is a 50/50 interpolation of Living and Fast. Fast and Living2 descend from Living. Cross-parent differences combine training history and practice distribution. Only within-row width contrasts isolate the intervention. The nine 64-wide careers are read from the previous archive. Verify both checkpoint digests and the configuration at each age. Reproduce the original first two control updates, identical inherited sampled actions and physics over the first rollout, and exact split vs uninterrupted recovery before admitting the 12 new careers.

Each arm uses seeds 209101–209103, the full parent actor including per-joint log standard deviations, 413 inputs, 64×64 tanh actor and a fresh value network and optimizer. Keep eight 512-step lanes, four per distance, Adam at 4.5e-6, seven epochs, batch 512, no advantage or observation normalization, clip 0.18, entropy 0, value weight 0.5, global gradient norm cap 0.5, discount 1 and GAE 0.995. Reward is the fraction of legal clearances plus, on success, one and 0.10 times the unused time fraction. No imitation loss. All other inputs are inherited by copying the control job and overriding only critic width.

- Save at 393,216, 786,432, 1,179,648, 1,572,864, 3,145,728, 6,291,456 and 12,582,912 decisions. Complete every admitted seed. Base workload is 150,994,944 new decisions plus 113,246,208 reused. Exact preflight work is separate.
- The principal comparison is fixed at 12,582,912 decisions on both official ordinary distances for Mix2-C 128 vs 64. Report all seed differences and their mean. Other comparisons, including any longer training, are secondary. Seeds share a starting actor and represent continuation variability.
- Decide the sole optional extension using development data alone. From half to full budget require any positive ordinary/hard completion or paired ordinary speed change, at least 20 joint ordinary finishes at each distance, no ordinary decline beyond 5 percentage points or 3% speed, and less than 10 points of hard loss. Require two of three qualifying seeds. Rank by qualifying count then median worst-distance hard completion, ordinary completion and finishing speed. Stable ties use the parent and width tuple. Admit the top qualifying block when 1.35 times twice the slowest last increment time plus two hours fits the December 28 target. Continue all three seeds and both widths to 25,165,824 decisions, up to 75,497,472 additional decisions. Copy the control state to a new directory. The target is an admission forecast. Only the inherited December 31 operational limits stop admitted work.
- Independently of extension, select once per width and seed on the seven common ages using the 176-case validation panel per length. Prefer checkpoints retaining parent ordinary completion within 5 points, paired pace within 3%, at least 20 joint finishes and nominal completion within 5 points at each distance. Rank by worst-distance hard completion, then ordinary completion, then ordinary successful speed. Earliest age breaks ties. Apply the same ordering across the three seed nominees to identify the best deployment per width. Keep the deep endpoint separate.
- Seal the decision, selection, eligibility, checkpoint identities and fresh keys before scoring. Include prior shortlisted competitors without consulting their confirmation scores. Fresh keys start at 2,100,000,000 with three groups spaced by 1,000. Each includes 32 nominal, 96 ordinary and 48 hard scenarios per distance. The second module uses the official additional 15,000,000 offset. A locked restart resumes only this roster. Any future intervention would require a new registration and a fresh disjoint panel.

## Reading the results

Use the existing independent legal judge, three hurdles over 24 m in 12 s and six over 48 m in 24 s, deterministic native inference, identical starts, layouts and physics. Each distance has 528 fresh races per policy. Report completion and joint-finisher speed with 97.5% paired scenario intervals. Require 20 joint finishes and a positive lower bound on one endpoint while the other stays within the 5-point completion or 3% speed margin. Require nominal loss at most 5 points. Flag hard loss of 10 points or more or a hard upper bound below −5 points. Report strict improvements separately.

Control wins without a supported frozen-parent gain are compatible with preservation. Check development completion area under the curve, normalized by elapsed decisions including the frozen starting point, for sample efficiency. Compare late decline, seed spread and peak-to-end loss for stability. Interpret single-checkpoint wins separately from reproducibility. The selection panel is exploratory. Fixed and selected estimates share the fresh panel.

Use the existing one-sided paired discordance and paired speed tests with Holm adjustment across the predeclared reference comparisons. Show observed frontier changes separately from supported displacement. A champion must beat all distinct locked competitors at both lengths, including the new candidates, with the conservative all-pairs adjustment. Scenario inference describes those policies. Three seeds cannot establish broad method superiority.

At each rung compare noisy frozen actors' own realized terminal returns against their critics on 16 separate diagnostic races from 2,070,000,000. Share the noise stream and course keys, with the corresponding training distribution. Report per-step errors, bias, explained variance and nearest-bar windows up to 1.85 m on either side with a central ±0.35 m crossing region. Landing is a positional proxy. These targets include policy noise and the states visited vary across actors. Log summaries use the last 64 updates and the first minibatch gradient sample per update. Post-clip actor norm is an estimate before Adam. Probe metrics cannot select athletes.

## Run and recover on the research host

Use the sibling checkout layout and historical assets from the final campaign. From the new checkout's extras directory run

```bash
export OLYMPICS_PYTHON="$(realpath -s ../../.venv/bin/python)"
./run -m unittest critic_study.test_study finish_line.test_decisions
./run -m critic_study.check_archive
bash critic_study/service.sh
systemctl --user status impossible-olympics-critic.service
```

The service verifies the predecessor completion and verdict digest and waits for lease release. It holds zero slots while waiting. The optional Spring recovery runs alongside critic work in a separate pool of up to six workers. Both queues submit their combined demand under one lock. Critic work can use up to 14 workers during Spring and 20 afterwards. If Spring fails its bounded retries, the recovery status records the unresolved result and the critic queue continues. An absent Spring decision does not block the handoff. It uses the shared 20-worker gate with generic backfill and the existing 20 GiB reserves per partition, watchdog, atomic markers, verified rolling checkpoints and bounded retries. Dispatch may defer for heat, memory or storage. No previous worker is stopped.

Use the installed `critic_study.service` entry point. It supersedes the original waiting loop in the sealed study module and invokes the same registered schedule. The operational change is recorded by digest in the local status. The Spring proof and original failure receipts remain alongside the prior research.

Read `rl-critic-local/status.json` for the handoff, `active.json` for dispatch and `LATEST.md` for paired summaries. The same directory holds CSVs and completion, pace, critic and frontier PNGs. The raw archive is under `extras/results/artifacts/critic-capacity-v1/` on shared storage. Keep the checkout, prior campaign worktree and archives in place. After an abnormal stop, inspect the user journal and any quarantine before starting the same service. Never delete seals to resume. To rebuild the summaries from committed receipts only, source the local environment with export enabled and run `./run -m critic_study.report`. Reporting runs after each matched rung and after confirmation. Control receipts, development outputs and fresh evidence remain separately identifiable.
