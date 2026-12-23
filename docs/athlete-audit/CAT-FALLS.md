# Cat fall-aware pilot

## Rule fixed before the pilot

The planar Cat can legally leave the ground and can pitch in flight. A pitch threshold alone cannot distinguish an aerial maneuver from a collapse. Use solved floor contact loads and orientation at the start of each 10 ms MuJoCo substep. Classify support by foot, shin/thigh, or torso/head, and track when the torso’s dorsal axis points down. Floor contact forces come from the native solver. Normalize their summed vertical component by the Cat’s mass times the current gravity, so the same fraction of body weight has the same meaning on Earth and on the Moon.

The main rule declares a fall after **100 ms continuously** meeting either criterion:

- The torso or head carries at least **10% of local body weight** through the floor.
- The torso’s dorsal axis points down and the floor carries at least **10% of local body weight** through any body part.

The load floor filters incidental touch and negligible force. The dwell threshold allows a brief scrape or contact during recovery. At confirmation, attribute the fall to the start of the sustained episode and hold distance there. Report confirmation time too. Check robustness to 50 and 200 ms at the primary load fraction, and to 5% and 20% of body weight at the primary dwell time. These are operational scoring choices, not estimates of injury or a universal definition of falling.

Report foot-supported locomotion, other limb support, flight, trunk support and inverted support separately. An inverted airborne sample is still flight. Count a foot-to-foot flight of at least 80 ms with upright, trunk-free takeoff and landing as a jump proxy. It measures a supported aerial phase, so a running stride can count. It does not certify hurdle clearance. Ground-supported inversion remains visible, including its elapsed time and horizontal displacement, even if the primary score has already terminated. The race continues in a separate diagnostic replay to show the motion responsible for any score change.

## Matched pilot

Use the first 12 confirmation keys for eight released Cat checkpoints. The six running events are Earth, Moon, ice, weak leg, ice surprise, and Moon-to-ice. This selection spans the original Atlas, Earth-only speed, static practice, switching practice, learned-rival and random continuations, plus two hurdle specialists. Use the familiar and combined-shift hurdle layouts for Vault and sprint/pace. Compare each untruncated replay against the original physical fingerprint, start hash, final distance and trajectory hash before applying the rule. No new training or change to the locked evaluator is involved.

Hurdle replays retain the original legal judge and its existing tilt, contact and finish stops. The support rule can flag an additional failure before that endpoint. It cannot infer a later recovery or rehabilitate a run censored by the existing judge. Thus the running ranking is the primary fall-aware analysis and the hurdle results are a diagnostic compatibility check.

## Pilot results

All **624 untruncated trajectories** matched the earlier audit hashes and physical fingerprints exactly. The corrected scores come from the same motions. Across **576 running trials**, the primary rule flagged **69 falls**. The first loaded posture was trunk support in 36 and inverted support in 33. The falls occurred on full-race Moon (**42**) and Moon-to-ice (**27**). The duration sensitivity flagged 69 at 50 ms and 68 at 200 ms. The 5% and 20% load thresholds each flagged 69 at 100 ms. These checks cover the selected cases, so they cannot establish that the thresholds are insensitive elsewhere.

| Cat checkpoint | Raw six-event mean | Fall-aware mean | Falls / 72 |
| --- | ---: | ---: | ---: |
| 67112-T8 | 92.26 m | 92.04 m | 2 |
| 67112-random | 91.48 m | 91.48 m | 0 |
| 67112-T6 | 87.01 m | 86.84 m | 1 |
| 67112-T5 | 84.57 m | 83.19 m | 9 |
| Historical Atlas | 78.95 m | 78.95 m | 2 |
| Earth-only 67129 | 75.32 m | 74.13 m | 21 |
| Vault | 48.57 m | 48.13 m | 16 |
| sprint/pace/896 | 47.32 m | 47.15 m | 18 |

The six-event order and the winner of each individual event stayed the same. Some positions below first changed on Moon. At the run level, **17** trials lost more than 5 m. The largest correction was on a Moon start for 67112-T5, where a sustained fall began at 5.43 s. The raw 29.22 m became 1.72 m at fall onset. Leg-supported motion and airborne rotation remain distinguishable from post-fall displacement. Low-force trunk-only touches receive their own descriptive label in the export. That label was refined by processing the preserved substep signals. It had no effect on any primary or sensitivity scores.

Across **48 hurdle replays**, the supplemental criterion flagged no additional falls before the existing termination. Vault kept 10/12 legal finishes on each layout. sprint/pace kept 9/12 on each. The flight proxy records running strides as well as hurdle jumps. Use the existing independent judge for actual bar clearance.

**Recommendation.** Use fall-aware distance and fall-free completion together when selecting Cats for robustness, especially under low gravity. Keep raw distance and inverted-ground travel as diagnostics. The pilot supports re-evaluating Cat running candidates if a future selection decision depends on low-gravity resilience. It does not justify a full rerun or retraining now. Use additional independent starts and more checkpoints before asserting a rank change outside this sample. The original Tier 1 and broad-audit raw-distance results remain the evidence for their original scoring rules.

[Per-checkpoint and per-event data](evidence/cat-fall-pilot.csv) · [Reproducibility manifest](PROVENANCE.md)
