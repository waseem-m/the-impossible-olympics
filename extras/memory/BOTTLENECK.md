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

## Observed results

Every one of the **3,072 factual trials** reproduced the published key, fall, stop, result, consecutive prefix, jump count, first hit and rounded displacement. Each of seven conditions was re-integrated from reset, for **21,504 trajectories**. [Code](crossing.py) compares all nine joint coordinates bit-for-bit through the first second-bar decision, or through the entire scored race if the cue never arrives. This test uses the original unbatched CPU actor. Disabling one collision pair on a private MuJoCo model leaves the usual cached courses intact. The projected obstacle is still sensed at its nominal position. Empty ground has that cue masked.

**First obstacle.** Of 846 broken Academy streaks at bar one, 725 were collisions. Heights of 12, 22 and 32 cm gave 303, 250 and 137 legal first jumps in 512 races each. The height changes with reset in those results. The crossed intervention below holds the reset fixed.

**Next approach.** Of the 619 Academy failures after exactly one legal jump, 339 stopped before crossing bar two with no contact with that bar. Of these, 331 fell and 94 never got its cue. Another 232 hit it. Of 18 runners who chained three legal jumps, nine timed out, one fell and eight reached 24 m legally. Finishing speed matters for that small group. Extending the deadline without changing preceding actions would still leave all 1,460 falls in place. Changing the observed deadline can itself change actions.

The [classification](evidence/crossing/failures.csv) checks for contact with the failed obstacle first, then absence of torso crossing, incomplete passage, insufficient flight or take-off, then landing. It uses the first invalid obstacle, followed by terminal status if all jumps counted. Diagnostic time records first hit, stop, crossing or the available landing check according to the reason. This is an ordered accounting of rulings, not a claim about the earliest bad motor command.

### Would the athlete still fall without a hurdle?

The finish here is a **diagnostic line at 15 m**, two metres past bar two. All starts stay in the first two rows. The last two restrict attention to an upright runner already certified through obstacle one at the instant of the second cue.

| Starting group | Starts | Solid | Projected | Empty |
|---|---:|---:|---:|---:|
| Academy | 1,536 | 196 | 342 | 426 |
| Direct | 1,536 | 621 | 773 | 903 |
| Academy, first secure | 596 | 135 | 227 | 281 |
| Direct, first secure | 1,030 | 553 | 684 | 785 |

* Across the complete Academy sample, turning off physical contact added 9.51 percentage points of upright arrivals [5.27, 13.74]. Removing the cue too added 5.47 [1.78, 9.16]. These paired intervals are descriptive, with no correction for the other exploratory questions.
* Even with a clean first jump and an empty second stretch, **315 of 596 still fell** before reaching 15 m upright. Removing the hurdle and cue helped in 160 pairs and hurt in 14. An obstacle can occasionally keep a stumbling runner up or induce a helpful manoeuvre.
* The [counts](evidence/crossing/counts.csv) weight trials equally. In the restricted Academy subset only 15 training seeds contributed. The [effects](evidence/crossing/effects.csv) also give equal-seed means, which differ because eligibility varies. Comparing the two selected coach subgroups does not identify an effect of the practice schedule.

### Did the right height reading solve it?

In 1,536 paired Academy starts, a genuine 12 cm second hurdle with a 12 cm reading yielded 113 two-jump streaks. A 32 cm bar with the same reading yielded 49. With a 32 cm reading the counts were 106 and 39. Averaging across both physical heights, accurate readings changed this outcome by −0.10 percentage points versus inverted readings [−0.66, +0.47]. That result is specific to these existing controllers, the crossed settings and this endpoint. It gives no basis for discarding height information from a newly trained runner.

Among eligible starts the median forward speed when the next cue appeared was 2.59 m/s in the 71 successful two-jump streaks and 3.02 m/s in the other 525. [Entry summaries](evidence/crossing/entry.csv) condition on outcome. Speed could be a consequence of a better first landing or a marker of which athlete arrived. This motivates an intervention, not a causal speed target.

**Training implication.** Test incentives to avoid first contact and carry controlled forward motion through the landing zone, alone and together. Include unchanged additional practice, more exploration and a longer credit horizon. Judge them on real legal finishes. See the [separate acquisition branch](https://github.com/waseem-m/the-impossible-olympics/tree/hurdle-clinic/extras/clinic).

### Reproduce

From `extras/` in the [project environment](../../README.md) run the following. The first line checks saved evidence only. Use fresh destinations for a simulation repeat. Data include [one row per condition](evidence/crossing/trials.csv.gz), [original policy identities](evidence/crossing/receipt.json) and [paired switches](evidence/crossing/switches.csv). A negative prefix or finish on the two non-solid variants means the official score is undefined.

```bash
./run -m memory.crossing_report memory/evidence/crossing
./run -m unittest memory.test_crossing memory.test_summary
./run -m memory.crossing results/memory/obstacle-repeat --workers 9
./run -m memory.crossing_report results/memory/obstacle-check --pack results/memory/obstacle-repeat
```

### Classroom reveal

[The Vanishing Hurdle](films/The_Vanishing_Hurdle.mp4) asks which lane reaches 15 m upright. Pause just before the first reveal. We stop each lane at the first fall or the diagnostic line and hold its last real pose. The foot inset redraws the same simulated shapes at 3× scale. The first impact plays at one-fifth speed, 4 ms per frame, surrounded by 50 fps real time and explicitly marked pauses. The outlined bar exists in the runner's inputs, without a physical collision pair.

These are **illustrations selected by outcome**. For each desired arrival pattern in solid, projected, empty order (011, 001, 000), take the first eligible seed and key in ascending order. Require a second cue before 4.4 s and three arrivals or falls by 8 s. Require contact on the solid bar for 011 and none for the others. For 000 keep all three terminal displacements at least 9.75 m for legibility. This chose Academy 3301 on 330036, 330019 and 330042. The last slide includes all 596 eligible starts from 15 training seeds. These frequencies cannot be estimated from the three selected cases.

From `extras/` run `./live/run -m memory.vanish ../memory/films --verify` to replay and check the published film. Use `./live/run -m memory.vanish ../results/memory/vanish-new` for a new 1080p50 master. A preview with `--preview` requires its own fresh folder.
