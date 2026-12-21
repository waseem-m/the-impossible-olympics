# Between the jumps

**Exploratory follow-up · 22 December 2026.** A diagnostic for the Academy. The coaching experiment remains a separate test. Keep the original race and rulings unchanged.

## Where does it go wrong?

Count consecutive legal jumps in the published [development exams](../academy/evidence/confirm.npz). The first inspection of unit 128 found the following counts.

| Coach | Starts | One or more | Two or more | Three | Legal finish |
|---|---:|---:|---:|---:|---:|
| Academy | 1,536 | 690 | 71 | 18 | 8 |
| Direct | 1,536 | 1,088 | 364 | 113 | 100 |

This motivated a look at obstacle two. The original data already ruled out a simple deadline story. In 1,460 Academy trials the biped fell. A hit and a fall can occur together. Balance forgetting alone cannot identify a mechanism. Also check whether the runner ever mastered jumping while moving.

## Plan before re-simulation

Use both full cohorts, no replacements. On every factual trial recover the first failed requirement and its time. Separate a hit, never reaching the obstacle, an incomplete crossing, missing qualifying flight or take-off, an unstable landing and a subsequent fall or timeout. Describe entry height, speed and tilt. Report the order used to classify simultaneous failures. A failed exam is stricter than failing to get down the track.

What if the next bar were a hologram? Repeat from the same reset, with the same frozen CPU actor, MuJoCo integrator, deadline, first and third obstacles. Change only the middle one. Use the normal course as reference.

* **Solid → projected.** Keep the reading but turn off the second collision pair. A difference in upright arrival at 15 m shows the total effect of removing physical contact, including feedback after that contact.
* **Projected → empty.** Also blank the second obstacle features. The next real obstacle is first visible beyond 16.4 m. Any change at 15 m measures the total effect of the cue when contact with that bar is impossible.
* **12 or 32 cm, crossed with a 12 or 32 cm reading.** Keep other heights fixed, allowing repeats. Compare the two physical heights holding the reading fixed, then both accurate settings, and test whether matching the reading to height improves the first two legal clearances. The factorial settings can be unfamiliar. Simple and sensor-matched effects answer different questions.

Define arrival as first torso crossing 15 m **strictly before** an examiner fall. A projected or empty course has no legal second-bar score. Demand exact pose agreement up to the first second-bar cue across all conditions and check the solver never hits the disabled obstacle. Restore the factual result against the original per-start table. Retain starts that never see the cue. Report paired changes over all starts with descriptive 95% intervals across the 16 training seeds. Show separately the subset with a first jump already adjudicable as legal before the second cue and an upright decision at that cue, using pre-cue information only. No subgroup is a new independent sample. Visual examples will be identified as illustrations. No method selection, revised grades, training feedback or change to the championship.

These interventions isolate narrow pathways in frozen behaviour. A bar can support a stumbling runner. An image of a barrier can trigger a poor attempt without any contact. An empty stretch can reveal unstable locomotion carried over from an earlier landing. None establishes how another reward, exploration schedule, practice budget or body would have changed learning.
