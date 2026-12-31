# Corrected race evidence

This release follows the [registered correction](../../../extras/correction/README.md). It covers 42 base careers, 27 extensions and 510 checkpoints. Three independent training seeds share each experimental condition. Matched race starts are repeated measurements of a policy.

The original training and original judge form the historical comparison. Development and validation changes compare it with corrected training and corrected evaluation. They cannot isolate the two effects. Frozen historical competitors are judged again on each corrected confirmation panel.

[Matched learning curves](trajectory.csv) · [Stability](stability.csv)

Completion is measured over all starts. Speed columns describe finishers in metres per second. Paired speed columns are fractional changes on at least 20 joint finishes. A missing value means inadequate support or an unavailable archived comparison. Peak loss uses the best completion minus endpoint completion. Each historical or corrected curve uses its own frozen parent at decision zero. We show both losses with and without this point, on the mean curve and by [seed](stability-seeds.csv). The failure bins count the four equal distance intervals.

## Final

78 frozen policies, 528 fresh starts per distance. The historical rule returned an ineligible choice for 5 of 24 career lists. The same-seed guard falls back to its own parent when no candidate passes.

[Confirmation](Final-confirmation.csv) · [Selection audit](Final-selection.csv)

Overall champion under the registered support rules — none established.

The validation nominee after the eligibility check was **Mix2-C-speed0.1-gae0.995-kl0-209102-12582912**.

Confirmation retention · 24 m passed, 48 m passed. Retention passed at both distances. No automatic promotion.

The registered validation nominee was Mix2-C-speed0.1-gae0.995-kl0-209102-12582912. Its ordinary completion and jointly supported speed changes below use frozen Living as reference.

- 24 m · +9.38 percentage points, -0.33% paired speed, 261 joint finishes. Hard-condition warning False.

- 48 m · +22.57 percentage points, +0.45% paired speed, 194 joint finishes. Hard-condition warning False.

## I

117 frozen policies, 528 fresh starts per distance. The historical rule returned an ineligible choice for 0 of 21 career lists. The same-seed guard falls back to its own parent when no candidate passes.

[Confirmation](I-confirmation.csv) · [Selection audit](I-selection.csv)

Overall champion under the registered support rules — none established.

The table gives unweighted means of three matched seed differences. Completion uses percentage points. Speed uses joint finishers and requires support in all three seeds. A positive endpoint difference can reflect less deterioration. It does not establish that an athlete surpassed its frozen parent.

| Comparison | Course | Completion | Speed | Hard completion |
|---|---:|---:|---:|---:|
| Fast-128-fixed | 24 m | -5.09 | +0.55% | -0.00 |
| Fast-128-fixed | 48 m | -3.59 | +1.16% | +5.56 |
| Fast-128-selected | 24 m | -3.36 | +1.94% | +5.09 |
| Fast-128-selected | 48 m | -9.38 | +1.35% | +3.01 |
| Fast-128-selected-eligible | 24 m | -3.36 | +1.94% | +5.09 |
| Fast-128-selected-eligible | 48 m | -9.38 | +1.35% | +3.01 |
| Living2-128-fixed | 24 m | -1.62 | -0.20% | -2.55 |
| Living2-128-fixed | 48 m | +10.65 | +0.32% | +12.04 |
| Living2-128-selected | 24 m | +0.81 | +0.44% | -3.70 |
| Living2-128-selected | 48 m | +4.05 | -0.37% | +3.01 |
| Living2-128-selected-eligible | 24 m | +0.81 | +0.44% | -3.70 |
| Living2-128-selected-eligible | 48 m | +4.05 | -0.37% | +3.01 |
| Mix2-128-fixed | 24 m | +3.70 | -2.07% | -1.39 |
| Mix2-128-fixed | 48 m | -1.74 | -0.53% | -5.32 |
| Mix2-128-selected | 24 m | +0.58 | -0.47% | +5.32 |
| Mix2-128-selected | 48 m | -1.74 | -0.27% | +6.25 |
| Mix2-128-selected-eligible | 24 m | +0.58 | -0.47% | +5.32 |
| Mix2-128-selected-eligible | 48 m | -1.74 | -0.27% | +6.25 |
| Mix2-256-fixed | 24 m | -5.56 | -3.02% | -0.46 |
| Mix2-256-fixed | 48 m | -25.35 | -4.86% | -12.50 |
| Mix2-256-selected | 24 m | +0.35 | -1.80% | +1.85 |
| Mix2-256-selected | 48 m | -8.56 | -1.85% | -0.46 |
| Mix2-256-selected-eligible | 24 m | +0.35 | -1.80% | +1.85 |
| Mix2-256-selected-eligible | 48 m | -8.56 | -1.85% | -0.46 |

## II

154 frozen policies, 528 fresh starts per distance. The historical rule returned an ineligible choice for 0 of 21 career lists. The same-seed guard falls back to its own parent when no candidate passes.

[Confirmation](II-confirmation.csv) · [Selection audit](II-selection.csv)

Overall champion under the registered support rules — none established.

[Width × duration by seed](II-interactions.csv) · [Matched means](II-interaction-means.csv)

The effect subtracts the reference width’s change from the wider critic’s change between 12.58M and 25.17M decisions. Completion includes all starts. Speed in m/s requires at least 20 finishes shared by all four policies per seed. The per-seed 97.5% intervals quantify scenario uncertainty only. Means require three supported seeds.

| Parent | Contrast | Ordinary course | Completion | Speed | Supported seeds |
|---|---|---|---:|---:|---:|
| Fast | 128 vs 64 | 24 m | +5.44 pp | +0.002 | 3/3 |
| Fast | 128 vs 64 | 48 m | -10.76 pp | -0.003 | 3/3 |
| Living2 | 128 vs 64 | 24 m | +2.08 pp | -0.145 | 3/3 |
| Living2 | 128 vs 64 | 48 m | -3.70 pp | -0.213 | 3/3 |
| Mix2 | 128 vs 64 | 24 m | -7.29 pp | +0.088 | 3/3 |
| Mix2 | 128 vs 64 | 48 m | -10.19 pp | -0.023 | 3/3 |
| Mix2 | 256 vs 64 | 24 m | +4.51 pp | +0.190 | 3/3 |
| Mix2 | 256 vs 64 | 48 m | +10.19 pp | +0.283 | 3/3 |

The table gives unweighted means of three matched seed differences. Completion uses percentage points. Speed uses joint finishers and requires support in all three seeds. A positive endpoint difference can reflect less deterioration. It does not establish that an athlete surpassed its frozen parent.

| Comparison | Course | Completion | Speed | Hard completion |
|---|---:|---:|---:|---:|
| Fast-128-fixed | 24 m | +0.46 | +0.10% | +0.69 |
| Fast-128-fixed | 48 m | -13.54 | +0.36% | -8.80 |
| Fast-128-selected | 24 m | -4.75 | -1.98% | +3.94 |
| Fast-128-selected | 48 m | -21.41 | -1.38% | -11.34 |
| Fast-128-selected-eligible | 24 m | -4.75 | -1.98% | +3.94 |
| Fast-128-selected-eligible | 48 m | -21.41 | -1.38% | -11.34 |
| Fast-128-start | 24 m | -4.98 | +0.40% | -3.70 |
| Fast-128-start | 48 m | -2.78 | +1.01% | -1.16 |
| Living2-128-fixed | 24 m | +0.81 | -4.02% | +5.32 |
| Living2-128-fixed | 48 m | +12.73 | -4.95% | +18.29 |
| Living2-128-selected | 24 m | +9.03 | +0.18% | +8.33 |
| Living2-128-selected | 48 m | +25.58 | +0.65% | +15.28 |
| Living2-128-selected-eligible | 24 m | +9.03 | +0.18% | +8.33 |
| Living2-128-selected-eligible | 48 m | +25.58 | +0.65% | +15.28 |
| Living2-128-start | 24 m | -1.27 | -0.06% | +1.85 |
| Living2-128-start | 48 m | +16.44 | +0.34% | +14.35 |
| Mix2-128-fixed | 24 m | -5.09 | +0.73% | -3.01 |
| Mix2-128-fixed | 48 m | -11.00 | -1.09% | -3.01 |
| Mix2-128-selected | 24 m | -5.09 | +2.16% | -1.62 |
| Mix2-128-selected | 48 m | -19.68 | +1.66% | -6.02 |
| Mix2-128-selected-eligible | 24 m | -5.09 | +2.16% | -1.62 |
| Mix2-128-selected-eligible | 48 m | -19.68 | +1.66% | -6.02 |
| Mix2-128-start | 24 m | +2.20 | -2.01% | -3.01 |
| Mix2-128-start | 48 m | -0.81 | -0.43% | -6.25 |
| Mix2-256-fixed | 24 m | +0.35 | +2.28% | +0.23 |
| Mix2-256-fixed | 48 m | -11.11 | +2.25% | -8.80 |
| Mix2-256-selected | 24 m | +0.00 | +0.53% | -2.31 |
| Mix2-256-selected | 48 m | -9.61 | +0.17% | -6.48 |
| Mix2-256-selected-eligible | 24 m | +0.00 | +0.53% | -2.31 |
| Mix2-256-selected-eligible | 48 m | -9.61 | +0.17% | -6.48 |
| Mix2-256-start | 24 m | -4.17 | -3.21% | +0.93 |
| Mix2-256-start | 48 m | -21.30 | -5.34% | -7.64 |

## III

175 frozen policies, 528 fresh starts per distance. The historical rule returned an ineligible choice for 0 of 27 career lists. The same-seed guard falls back to its own parent when no candidate passes.

[Confirmation](III-confirmation.csv) · [Selection audit](III-selection.csv)

Overall champion under the registered support rules — none established.

[Width × duration by seed](III-interactions.csv) · [Matched means](III-interaction-means.csv)

The effect subtracts the reference width’s change from the wider critic’s change between 12.58M and 25.17M decisions. Completion includes all starts. Speed in m/s requires at least 20 finishes shared by all four policies per seed. The per-seed 97.5% intervals quantify scenario uncertainty only. Means require three supported seeds.

| Parent | Contrast | Ordinary course | Completion | Speed | Supported seeds |
|---|---|---|---:|---:|---:|
| Fast | 128 vs 64 | 24 m | +1.50 pp | -0.015 | 3/3 |
| Fast | 128 vs 64 | 48 m | -13.66 pp | -0.011 | 3/3 |
| Fast | 256 vs 64 | 24 m | -6.94 pp | +0.215 | 3/3 |
| Fast | 256 vs 64 | 48 m | -21.41 pp | +0.262 | 3/3 |
| Fast | 256 vs 128 | 24 m | -8.45 pp | +0.215 | 3/3 |
| Fast | 256 vs 128 | 48 m | -7.75 pp | +0.254 | 3/3 |
| Living2 | 128 vs 64 | 24 m | +0.35 pp | -0.145 | 3/3 |
| Living2 | 128 vs 64 | 48 m | -0.35 pp | -0.227 | 3/3 |
| Living2 | 256 vs 64 | 24 m | +7.99 pp | -0.004 | 3/3 |
| Living2 | 256 vs 64 | 48 m | +8.33 pp | -0.010 | 3/3 |
| Living2 | 256 vs 128 | 24 m | +7.64 pp | +0.144 | 3/3 |
| Living2 | 256 vs 128 | 48 m | +8.68 pp | +0.233 | 3/3 |
| Mix2 | 128 vs 64 | 24 m | -4.75 pp | +0.101 | 3/3 |
| Mix2 | 128 vs 64 | 48 m | -11.81 pp | -0.024 | 3/3 |
| Mix2 | 256 vs 64 | 24 m | +2.89 pp | +0.193 | 3/3 |
| Mix2 | 256 vs 64 | 48 m | +13.54 pp | +0.298 | 3/3 |
| Mix2 | 256 vs 128 | 24 m | +7.64 pp | +0.086 | 3/3 |
| Mix2 | 256 vs 128 | 48 m | +25.35 pp | +0.318 | 3/3 |

The table gives unweighted means of three matched seed differences. Completion uses percentage points. Speed uses joint finishers and requires support in all three seeds. A positive endpoint difference can reflect less deterioration. It does not establish that an athlete surpassed its frozen parent.

| Comparison | Course | Completion | Speed | Hard completion |
|---|---:|---:|---:|---:|
| Fast-128-v64-fixed | 24 m | -2.08 | -0.07% | +3.01 |
| Fast-128-v64-fixed | 48 m | -16.44 | +0.14% | +0.23 |
| Fast-128-v64-selected | 24 m | -4.63 | -1.90% | +4.40 |
| Fast-128-v64-selected | 48 m | -23.50 | -1.40% | -3.70 |
| Fast-128-v64-selected-eligible | 24 m | -4.63 | -1.90% | +4.40 |
| Fast-128-v64-selected-eligible | 48 m | -23.50 | -1.40% | -3.70 |
| Fast-128-v64-start | 24 m | -3.59 | +0.68% | +0.93 |
| Fast-128-v64-start | 48 m | -2.78 | +1.23% | +0.23 |
| Fast-256-v128-fixed | 24 m | -6.48 | +4.53% | -10.65 |
| Fast-256-v128-fixed | 48 m | +4.28 | +3.05% | -12.04 |
| Fast-256-v128-selected | 24 m | +0.81 | +1.77% | -4.86 |
| Fast-256-v128-selected | 48 m | +15.97 | -0.67% | +4.40 |
| Fast-256-v128-selected-eligible | 24 m | +0.81 | +1.77% | -4.86 |
| Fast-256-v128-selected-eligible | 48 m | +15.97 | -0.67% | +4.40 |
| Fast-256-v128-start | 24 m | +1.97 | -1.98% | +5.56 |
| Fast-256-v128-start | 48 m | +12.04 | -4.19% | +4.86 |
| Fast-256-v64-fixed | 24 m | -8.56 | +4.27% | -7.64 |
| Fast-256-v64-fixed | 48 m | -12.15 | +3.00% | -11.81 |
| Fast-256-v64-selected | 24 m | -3.82 | -0.22% | -0.46 |
| Fast-256-v64-selected | 48 m | -7.52 | -1.94% | +0.69 |
| Fast-256-v64-selected-eligible | 24 m | -3.82 | -0.22% | -0.46 |
| Fast-256-v64-selected-eligible | 48 m | -7.52 | -1.94% | +0.69 |
| Fast-256-v64-start | 24 m | -1.62 | -1.31% | +6.48 |
| Fast-256-v64-start | 48 m | +9.26 | -2.81% | +5.09 |
| Living2-128-v64-fixed | 24 m | -0.12 | -4.16% | +8.56 |
| Living2-128-v64-fixed | 48 m | +11.11 | -5.18% | +15.51 |
| Living2-128-v64-selected | 24 m | +7.29 | +0.35% | +7.64 |
| Living2-128-v64-selected | 48 m | +24.88 | +0.72% | +9.03 |
| Living2-128-v64-selected-eligible | 24 m | +7.29 | +0.35% | +7.64 |
| Living2-128-v64-selected-eligible | 48 m | +24.88 | +0.72% | +9.03 |
| Living2-128-v64-start | 24 m | -0.46 | -0.17% | +6.02 |
| Living2-128-v64-start | 48 m | +11.46 | +0.43% | +10.42 |
| Living2-256-v128-fixed | 24 m | +3.36 | +5.56% | +6.02 |
| Living2-256-v128-fixed | 48 m | +9.38 | +6.73% | +0.46 |
| Living2-256-v128-selected | 24 m | +0.93 | +0.18% | +4.40 |
| Living2-256-v128-selected | 48 m | +3.82 | +0.93% | +7.41 |
| Living2-256-v128-selected-eligible | 24 m | +0.93 | +0.18% | +4.40 |
| Living2-256-v128-selected-eligible | 48 m | +3.82 | +0.93% | +7.41 |
| Living2-256-v128-start | 24 m | -4.28 | +1.32% | -3.47 |
| Living2-256-v128-start | 48 m | +0.69 | +0.65% | -3.94 |
| Living2-256-v64-fixed | 24 m | +3.24 | +1.04% | +14.58 |
| Living2-256-v64-fixed | 48 m | +20.49 | +1.08% | +15.97 |
| Living2-256-v64-selected | 24 m | +8.22 | +0.51% | +12.04 |
| Living2-256-v64-selected | 48 m | +28.70 | +1.56% | +16.44 |
| Living2-256-v64-selected-eligible | 24 m | +8.22 | +0.51% | +12.04 |
| Living2-256-v64-selected-eligible | 48 m | +28.70 | +1.56% | +16.44 |
| Living2-256-v64-start | 24 m | -4.75 | +1.22% | +2.55 |
| Living2-256-v64-start | 48 m | +12.15 | +1.26% | +6.48 |
| Mix2-128-v64-fixed | 24 m | -4.28 | +0.96% | +0.93 |
| Mix2-128-v64-fixed | 48 m | -13.66 | -0.95% | -3.01 |
| Mix2-128-v64-selected | 24 m | -7.64 | +2.20% | -1.39 |
| Mix2-128-v64-selected | 48 m | -20.14 | +1.80% | -10.19 |
| Mix2-128-v64-selected-eligible | 24 m | -7.64 | +2.20% | -1.39 |
| Mix2-128-v64-selected-eligible | 48 m | -20.14 | +1.80% | -10.19 |
| Mix2-128-v64-start | 24 m | +0.46 | -2.05% | -3.01 |
| Mix2-128-v64-start | 48 m | -1.85 | -0.67% | -5.32 |
| Mix2-256-v128-fixed | 24 m | +1.16 | +1.73% | +2.31 |
| Mix2-256-v128-fixed | 48 m | +1.04 | +4.29% | -6.94 |
| Mix2-256-v128-selected | 24 m | +6.25 | -1.71% | -1.39 |
| Mix2-256-v128-selected | 48 m | +12.50 | -1.21% | -2.08 |
| Mix2-256-v128-selected-eligible | 24 m | +6.25 | -1.71% | -1.39 |
| Mix2-256-v128-selected-eligible | 48 m | +12.50 | -1.21% | -2.08 |
| Mix2-256-v128-start | 24 m | -6.48 | -1.06% | +5.09 |
| Mix2-256-v128-start | 48 m | -24.31 | -4.40% | -9.95 |
| Mix2-256-v64-fixed | 24 m | -3.12 | +2.48% | +3.24 |
| Mix2-256-v64-fixed | 48 m | -12.62 | +2.55% | -9.95 |
| Mix2-256-v64-selected | 24 m | -1.39 | +0.39% | -2.78 |
| Mix2-256-v64-selected | 48 m | -7.64 | +0.33% | -12.27 |
| Mix2-256-v64-selected-eligible | 24 m | -1.39 | +0.39% | -2.78 |
| Mix2-256-v64-selected-eligible | 48 m | -7.64 | +0.33% | -12.27 |
| Mix2-256-v64-start | 24 m | -6.02 | -2.97% | +2.08 |
| Mix2-256-v64-start | 48 m | -26.16 | -4.87% | -15.28 |

A descriptive frontier entry does not establish superiority. A small cohort, shared ancestry and repeated selection limit method-level inference. The supplementary branches are separate from this release.

Verification SHA-256 `c08bec0f142f5495f00367099ff6351403f54b057812c6d2d644c8aac9fb0053`.
