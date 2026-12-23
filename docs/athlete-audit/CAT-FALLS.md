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
