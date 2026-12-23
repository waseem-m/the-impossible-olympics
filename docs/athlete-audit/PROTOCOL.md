# Frozen-athlete audit protocol

This is a new development benchmark for existing checkpoints. It uses frozen deterministic inference and fresh reset keys. It neither trains policies nor reads protected evaluation starts. The published Tier 1 studies, selection rules and verdict files stay in place. Rank the Cat and Biped populations separately.

## Entrants and selection

The registration enumerates the named historical roster, released Tier 1 motor policies and parent references, available final snapshots in the 342-run historical ledger, and the standardized Biped audit's published deployment ages and last ages. Historical supplemental checkpoints cover the original running releases, the raw Biped pilots, and the available ages from Leap's branch and close relatives. Record aliases, exact tensor-file fingerprints, deployment recipes, original ages and explicit exclusions. The 300 distinct archived endpoints in the screen agree with the prior immutable checkpoint and configuration hashes. Pool policies, learned selectors, composite policies without a direct motor output, and checkpoints with incompatible action cadence or unavailable bytes are outside this comparison. Packed Biped audit weights are stored in a directory named bank. These files contain policy coefficients.

Select the confirmation shortlist by the top three distinct file hashes per body for each screening metric (Earth distance, Moon-to-ice distance, familiar hurdle qualification, and qualification with both heights and spacing shifted). For running break exact ties by the order in the frozen registration. After observing saturated hurdle screening counts, the audit used legal finish time and consecutive clears to break ties in hurdle qualification, then the registration order. This amendment was made before testing any screen-selected checkpoint on the confirmation keys. Also include the original named running and hurdle comparison actors, the Cat recovery anchors, and all three seeds of the matched Tier 1 T1, T5 and T6 comparisons. Generalizing checkpoints can be missed by the small screen. The shortlist defines which actors qualify for the wider test.

Ignore actor labels from incompatible policies and keep failed adapter attempts. The initial preview caught a missing passage-history container. Two legacy `reference` files had been mislabeled as Cats in the supplementary inventory. Their original deployment registry identifies them as raw-view Bipeds. Preserve the failed preview records and apply the corrected adapters on the same keys. The corrected results enter the screening table.

## Shared evaluation

| Phase | Keys | Running | Hurdles |
| --- | --- | --- | --- |
| Compatibility check | First screening key | Earth, Moon-to-ice | Familiar |
| Screening across all entrants | 98418400–98418411 | Earth, Moon-to-ice | Familiar, both shifts |
| Confirmation | 98419600–98419695 | All nine Tier 1 schedules | Familiar, height, spacing, both |
| Leap diagnostics | First 48 confirmation keys | Earth, Moon-to-ice | No physical obstacles |

These keys sit outside the documented older development and evaluation blocks and outside the historical specialists' known 10–90 million reset generator. The audit cannot prove absence of collisions with every legacy 32-bit random training key. Initial positions and velocities, condition scripts and physical fingerprints are matched within a body, event and key. Running and hurdles have independent physical protocols. Identical conditions apply within each test.

- **Running.** The Tier 1 Lane runs for 20 seconds. Cat acts every 50 ms and Biped every 8 ms. Apply native actuator gains with the same law multipliers to every athlete. Count total horizontal displacement, survival, actual time, upright credit, disturbance exposure and distance during the first two seconds after restoration. Apply the shared fall rule and carry terminal distance forward. No advance warning in the main comparison. Legacy policies that can sense current law still receive it through their native features. Some actors lack any law input.
- **Hurdles.** Cat faces seven solid obstacles over 80 m with a 30-second limit. Biped faces three obstacles over 24 m with a 12-second limit. Use the existing Tier 1 judging code for contact, legal clearance, landing and fall. The first familiar run per entrant also uses the independent judge. Use the inherited spacing rules, which tie the Biped shift direction to the parity of the height-order key. Report the number of legal finishes first, then time among legal finishers, progress, consecutive clears and failures. A time from a finishing subset does not capture unreliability.
- **Sensors.** Preserve native feature order, amplitude, products and geometry. Bind historical readers to the shared simulator state. An obstacle-specific observation channel is vacant on an empty track. Show normalized time to deadline with each controller's existing floor. For hurdle policies, use the actual event horizon. Leave unavailable law channels vacant on Earth. Clinic policies retain their original two-block affine evaluation. Preserve the native six-command output and clip at the original action bounds. Rankings describe deployed policies with their own available information.
- **Inference.** Report fixed-actor paired bootstrap intervals over reset keys where informative. Evaluate whole events at the paired key level for pooled scores. The same training career often supplies multiple snapshots. Differences between selected actors cannot isolate curriculum, reward, architecture or training budget. Treat any recipe direction as a hypothesis for a future matched study.

## Leap tests

Compare Leap with its archived parent, terminal descendant and dedicated runners. Measure distance after one and two seconds, time before fall, distance per active second, early pitch, and freeze the physical horizon while changing only the clock that Leap sees. Test an explicitly simulated visual cue for ghost hurdles on an empty track to check whether the sensor can change the gait. The ghost detector advances cues at a synthetic crossing threshold. It is not a recreation of a hit against solid geometry. Independently test the inherited actor matrix at shared states, with and without matching the clock floor. Earlier tests of fixed policy layers describe a hypothesis, so verify tensor equality against the actual deployed bytes.

The no-warning comparison is primary. The Leap diagnostic separately gives selected historical running specialists advance warning to estimate how their performance changes when their original interface is restored. Keep those results out of the common ranking.

## Reproduction

Use the project's existing Python 3.12 and MuJoCo environment. Run from `extras/` with the original sibling research archives in place. Pass an empty absolute output directory on local or shared storage. Files already written are preserved. Set OLYMPICS_PYTHON to your existing project interpreter if its workspace path differs. The summary tables can be read without the archived checkpoints.

```sh
export OLYMPICS_PYTHON="$PWD/../../.venv/bin/python"
./run -m athlete_audit.benchmark "$output" lock
./run -m unittest athlete_audit.test_benchmark -v
./run -m athlete_audit.benchmark "$output" smoke
./run -m athlete_audit.benchmark "$output" screen --workers 8
./run -m athlete_audit.history "$output" --workers 4
./run -m athlete_audit.report "$output" shortlist
./run -m athlete_audit.benchmark "$output" confirm --workers 8
./run -m athlete_audit.leap "$output" --workers 4
./run -m athlete_audit.ancestry "$output"
./run -m athlete_audit.report "$output" screen --export "$output/tables"
./run -m athlete_audit.report "$output" confirm --export "$output/tables"
./run -m athlete_audit.leaders "$output" "$output/LEADERBOARDS.md"
./run -m athlete_audit.recipes "$output" "$output/tables/confirmed-recipes.csv" --horizon-proof "$output/tables/horizon-pair.json"
./run -m athlete_audit.diagnostics "$output" "$output/tables"
./run -m athlete_audit.plot "$output/tables/leap-diagnostic.csv" "$output/tables/leap-diagnostics.png"
```

The broad Clinic adapter repair can be run on the same development keys with `./run -m athlete_audit.benchmark "$output" repair`. It is unnecessary when running the current adapter implementation from the beginning. The early anchor pass can run before broad screening concludes. It precomputes the fixed Tier 1 core rows on the same confirmation keys and stores them in the same output directory. Do not run that pass and the full confirmation concurrently. The main procedure works without a separate anchor pass. The one-time supplemental adapter correction was recorded with `athlete_audit.history --repair`. A fresh run uses the corrected adapters directly.

The initial broad screen also exposed a Clinic adapter mismatch. Its combined policy expects the Academy's 64-element view alongside 413 visitor features. The initial running adapter supplied the 21-element Tier 1 view to the first block. The corrected adapter binds an empty-track Academy view to the same physical state. Preserve the initial errors and store corrected results under a separate directory using `athlete_audit.benchmark --workers 5` in `repair` mode. A fresh run uses the corrected view for both sports.
