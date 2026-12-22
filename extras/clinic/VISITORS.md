# Can an older specialist pass the Academy exam?

**Exploratory diagnostic · 22 December 2026.** Spring and Leap achieved frequent first-bar clearances in the earlier [isolated approach study](../results/analysis/response_summary.csv). They learned with different practice histories, sensors, hyperparameters and budgets. The first screen of Academy graduates rarely reached the second bar legally. Before building new training features, check whether the existing biped can ever chain its jumps using these older policies.

Keep the original 24 m, 12 s Academy rules, start distribution and MuJoCo dynamics. Use the three published classroom walkers on the 48 development starts 422004–422051. Always present the actual current height. Spring sees advance range up to 9.2 m away and both specialists get height below 3.6 m. Stride has no obstacle sensor. Compare the normal time input, including each specialist's original 50% floor, with a 20 s denominator on the same physical deadline. Only the first input belongs to the main diagnostic. Use the established sensor maps and six clipped actions at 125 Hz. Require a clean flight and stable landing, and inspect sensitivity to interpolation on every successful finish.

On the normal time input, independently zero the older features for early range (Spring), landing context (both), and products of estimated arrival time bins with body measurements (both). Include every combination and blank any corresponding height interactions too. Hold everything else fixed. Record loss or improvement when each input block alone is blanked. Verify identical observations and motions up to the first changed input. This asks whether the **existing** athlete relies on its wiring. Out-of-distribution inputs can break a good policy. Neither masking nor a successful visitor proves that adding an input to a new learner will help. That requires a separate controlled training intervention.

The two visitors and Stride supply no labels, initial weights or episode states to the matched seven-strategy retention study. Each is one trained actor. New starts do not replicate training uncertainty.

### First finding and independent check

The 48 starts gave **46/48** to Spring and **1/48** to Leap. Both cleared bar one on every start. Spring lost 17 finishes with preview alone blanked, 11 with landing alone blanked, and 40 with both blanked. Leap *improved* to 11/48 with both its phase products and landing information blanked. Components can interfere.

Verify **every** old record with the specialist's original movement loop rather than the Academy integration loop. Require identical poses and motor commands, independently rebuild jump legality from native transforms, and repeat with 96 new development starts 424002–424097. Repeat Spring's preview × landing factorial at its usual 12 s input and both guests at the original 20 s input. Also repeat Leap's striking joint ablation and normal 12 s input. No new checkpoint selection. Require zero discrepancy in poses, commands and outcomes before interpreting the first 48.

### The second test

All 768 first records matched in the independent replay. On the 96 additional starts, [the new results](evidence/visitors/repeat.csv) reproduced most of the effect. Here is how many races each policy completed legally.

| Observation change | First 48 | Next 96 |
|---|---:|---:|
| Spring, original | 46 | 91 |
| Hide long-range preview | 29 | 51 |
| Hide landing information | 35 | 67 |
| Hide both | 6 | 14 |
| Use 20 s on the time input | 17 | 21 |
| Leap, original | 1 | 7 |
| Hide phase and landing | 11 | 21 |
| Use 20 s on the time input | 2 | 5 |

Spring still passed **every first hurdle** in each row. Under the joint mask it fell on 53/96 and touched bars on 80/96, with overlap possible. Keeping the 12 s deadline and merely changing its time input cost 70 net passes. Leap's joint mask reversed the direction of the effect. The usefulness of an input appears to depend on the trained policy. A simple difference between these two specialists cannot isolate the role of their observations, training durations or ancestry. The [training ledger](BUDGET.md) and the experiment on acquiring the skill address separate questions.

Run the following from `extras/` in the project environment. Use unused output folders. The final check verifies the published sources, row identities, policy hashes and both tables.

```sh
./run -m unittest clinic.test_visitors clinic.test_clinic
./run -m clinic.visitors results/clinic/new-guests --workers 2
./run -m clinic.visitor_audit --input results/clinic/new-guests --out results/clinic/new-audit --workers 2
./run -m clinic.visitor_audit
```
