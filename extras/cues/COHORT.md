# The missing obstacle across 112 athletes

**22 December 2026 · Completed development diagnosis.** [Coach 4101](CASE.md) ran straight into trouble on an empty track. Its 24 flat attempts all ended between 7.753 and 7.953 m. Showing it three virtual obstacles brought every attempt to 16 m, with the original eight-second clock. Did the other athletes need the same signal?

[Protocol](PROTOCOL.md) · [Every student](evidence/cohort/students.csv) · [All contrasts](evidence/cohort/contrasts.csv) · [Matched training study](https://github.com/waseem-m/the-impossible-olympics/tree/memory-results/extras/memory)

![Across graduates the same sensor change can help, hurt or leave the result unchanged](cohort.png)

## Four runs per start

Take each final policy from seven strategies and 16 training seeds. Each runner faced the same first six starts, one per height order, on physically empty ground. Turn the virtual sensors on or off and display either the 8 or 12 second countdown. **All four branches get eight real seconds.** Keep going after the athlete reaches 16 m to find out whether it stays upright. Reconcile the native flat branch with the original scores. The 2,688 branches are repeated measurements of 112 controllers in 16 paired blocks.

| Change on empty ground | Average change in reaching 16 m | Improved | Worsened | Tied |
|---|---:|---:|---:|---:|
| Add sensors, 8 s display | −5.65 points | 24 | 45 | 43 |
| Add sensors, 12 s display | +1.34 points | 38 | 39 | 35 |
| Lengthen displayed clock, sensors off | −1.34 points | 25 | 34 | 53 |
| Lengthen displayed clock, sensors on | +5.65 points | 42 | 25 | 45 |

The mean interaction was +6.99 percentage points. The median effect in all four rows was zero. A tie can mean two failures. Excluding all seven runners from discovery seed 4101 left effects of −7.78 and −1.27 points for adding sensors at the short and long clocks. These are descriptive results on six starts per controller. For individual [paired differences](evidence/cohort/effects.csv) see also 24 m progress, full flat passes and distance.

## A rare but repeatable pattern

The broader [predefined profile](evidence/cohort/prevalence.csv) requires ≥48/96 legal races, ≥12/24 marker passes and ≤6/24 flat passes. Four met it. The marker and solid tests each require their own three legal jumps. The six-start probe above measures progress on empty ground and changes only the readings.

| Strategy and seed | Flat /24 | Marker /24 | Legal race /96 | 16 m without → with sensors, 8 s display /6 |
|---|---:|---:|---:|---:|
| Coach 4101 | 0 | 20 | 74 | 0 → 6 |
| Direct 4101 | 1 | 15 | 51 | 1 → 5 |
| Coach 4111 | 0 | 15 | 54 | 0 → 6 |
| Direct 4113 | 3 | 21 | 64 | 3 → 5 |

Only the discovery runner had zero flat passes and at least 20 passes in both matched obstacle tests. Two other qualifying runners remained after excluding that training seed. The pattern occurred in Direct as well as Coach. Among the nine runners with at least 48 legal finishes, short-clock cues added 33.33 points on average. That conditions on successful graduates and drops to 19.05 among the seven outside 4101. Neither estimate identifies an effect of coaching.

The clean demonstration is a change in one runner's behaviour when its readings change. The cohort shows why we should avoid prescribing virtual hurdles for every runner.

## Reproduce

From `extras/`, run `./run -m unittest cues.test_cues` then `./run -m cues.field`. The second command joins the [archived native marks](evidence/cohort/native.csv) and [counterfactual trials](evidence/group), checks identity, coverage and native parity, and regenerates the tables in a temporary directory. For a new figure run `./run -m cues.figure tmp/new-cohort.png` with an empty destination. [The original guide](README.md) covers the selected case and source reenactment.
