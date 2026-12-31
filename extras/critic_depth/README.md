# Critic capacity II · exploratory longer practice

The registered first critic investigation ended at 12,582,912 continuation decisions. No wider configuration met its two-of-three late improvement gate. This new study was authorized **after seeing those results**. Its findings are exploratory. The original registration, decision, test receipts and conclusions stand.

## Question and controls

Does the additional benefit of training from 12,582,912 to 25,165,824 decisions depend on critic width? Resume each skill from its own optimizer, value function, actor, exploration, simulator and RNG state. Keep the constant 4.5e-6 learning rate, original PPO settings and undiscounted mixed-distance reward. The two 64-unit actor layers stay trainable.

| Starting actor | Practice | Critic widths (two layers) |
|---|---|---|
| Fast Living | B, ordinary and hard | 64, 128 |
| Living2 | C, enriched hard spacing | 64, 128 |
| Mix2 | C, enriched hard spacing | 64, 128, 256 |

Seeds 209101–209103 are paired within each row. Reuse each Mix2 64-wide career in both comparisons. All 21 careers get exactly 12,582,912 additional decisions (264,241,152 total), with eight marks spaced 1,572,864 apart. No performance pruning. Before training, test each inherited state by round-tripping its restored packet and matching two consecutive PPO updates to split execution. These diagnostic decisions are accounted separately. Archive sources are read only.

## Analysis frozen before training

- Keep official 24 m / 12 s / three hurdles and 48 m / 24 s / six hurdles. At every mark evaluate the 72 development and 176 validation scenarios per distance and the same 16 noisy on-policy value probes. Copy only hash-verified development, validation and diagnostic inputs for the previous seven marks. Check parent references against the original panel.
- Rank all 15 ages per seed with the [existing validation rule](../critic_study/README.md), then compare width nominees with 45 opportunities each. Preserve both fixed endpoints regardless of rank. Identify development peaks, declines, late recoveries and normalized completion AUC without promoting on those alone.
- Freeze all nominations, the 76 prior competitors including Mix2-B (209103, 12.58M), and all additional endpoints before any fresh scoring. Each unique policy uses three blocks of 32 nominal, 96 ordinary and 48 hard races per length. Keys start at 2,120,000,000 plus 1,000 per block. The second module uses the usual 15,000,000 offset. Never import or tune against previous independent scores. Resume only the sealed roster after a lock.
- For each seed, tier, distance and wider critic report (wide end − wide start) − (64 end − 64 start) for legal completion on all scenarios and speed on common four-way finishes (at least 20). Positive values favor more improvement or less deterioration under wider critics. Show descriptive 97.5% paired scenario bootstrap intervals and the individual seed results. Overlapping contrasts share controls. Mean changes across three related continuation seeds cannot establish general method superiority.
- Keep fixed-age, selected-peak, frozen-parent and prior-frontier contrasts distinct. Apply the existing practical and strict rules, 20 joint finishes, 97.5% intervals, 5-point reliability and 3% speed margins, nominal and hard protections, Holm correction and all-pairs championship guard. A change in frontier position is descriptive. New policy claims require fresh matched comparisons. The previous 12.58M principal test remains a separate historical result.

## Operating the study

On the research host keep the previous worktrees and private archives in place. From the new checkout's extras directory use

```bash
export OLYMPICS_PYTHON="$(realpath -s ../../.venv/bin/python)"
./run -m unittest critic_depth.test_depth critic_study.test_study finish_line.test_final
bash critic_depth/service.sh
systemctl --user status impossible-olympics-depth.service
```

One user service claims priority via the existing shared 20-worker gate. Generic workers yield at recovery boundaries and fill unused slots. Longer expected careers enter first. Each completed cost receipt releases its own development, validation and probe jobs. Atomic markers and rolling recovery allow restart. Repeated failures quarantine work and withhold claims. Preserve the 20 GiB reserve on each filesystem and December 31 training and evaluation limits at 06:30 and 08:30 Israel time. Tonight and tomorrow are scheduling targets.

Check `rl-depth-local/status.json`, `active.json`, and `LATEST.md`. The evidence directory is `extras/results/artifacts/critic-depth-v1/`. Refresh tables and figures using `./run -m critic_depth.report` with the exported service environment after a completed rung. Check the journal and error receipts before restarting a failed service. Never reset a selection lock or rerun an independent bank to change a decision.
