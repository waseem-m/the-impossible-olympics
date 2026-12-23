# The invisible hurdle

**One selected Memory Coach graduate, seed 4101.** The [plan](PROTOCOL.md) predates the counterfactual runs and follows the discovery. The [144 original tests](evidence/case/reference.csv) for the final policy reproduced exactly on success, status, stop, fall, hit and reported distance. Its 74/96 hurdle finishes include **20/24** on the matched first block. Those 24 marker and solid runs yielded identical motor commands and body positions at every recorded 2 ms pose, even in the four failures. None touched or intersected a bar in that block. Other starts include a contact.

## Change the readings, leave the ground alone

Each row below gives exactly eight seconds on the **same empty floor**. Only the normalized time input and local obstacle channels change. We continue through 24 m. A full flat pass requires at least 16 m and staying upright to the end.

| Displayed horizon | Readings | Reached 16 m | Reached 24 m | Full flat pass | Median final distance |
|---|---|---:|---:|---:|---:|
| 8 s | None | 0 | 0 | 0 | 7.82 m |
| 12 s | None | 0 | 0 | 0 | 7.00 m |
| 8 s | Three virtual bars | 24 | 16 | 16 | 24.37 m |
| 12 s | Three virtual bars | 23 | 20 | 17 | 26.92 m |

The clock affects the gait. Changing it alone never rescued this athlete. Every native flat attempt hit the low torso threshold between 7.753 and 7.953 m. Two thirds passed even the full flat test with the native clock and the added readings. Passing a progress threshold, surviving the whole flat test and legally clearing three hurdles are different outcomes.

## What did the runner do?

Hold the 12-second clock fixed. [Every matched pair](evidence/case/motion.csv) had the same state and command history until the sensor activated about 3.6 m before the first bar. The motor command changed on that very step (median time 1.320 s). Between activation and 7 m or collapse, median longest flight with at least 15 mm clearance grew from **166 to 359 ms**. At 6 m, median torso height rose **0.872 → 1.319 m** and horizontal foot separation grew **0.165 → 0.599 m**. The foot most recently touching the ground switched in every pair, although the same foot led at 6 m. Median torso pitch barely changed (−0.781 vs −0.773 radians). At the instant the uncued body fell, its cued twin was still at a median 1.16 m. Foot touch uses capsule penetration as a geometric proxy. These measurements describe the response without assigning blame to one joint.

* **Approach matters.** At the 12 s clock, keeping only the first approach until the torso crossed 6 m got 24/24 to 16 m. Starting the cue only at the crossing got zero. Keeping it for one command got zero. Including the short post-crossing part of that first cue, but omitting the next two, got just 5/24. None of those four restricted variants passed the full eight seconds. Even useful input can change the later gait unfavorably.
* **Location matters more here than exact height.** Moving the first reading 1 m earlier or later left only 3 or 12 reaching 16 m. Reversing reported low and high values left 24, and reporting 22 cm everywhere left 23. The empty-floor tests say nothing about clearing actual misreported obstacles. Showing only the presence bit left three. Masking a channel can produce unfamiliar observations.
* **Feedback matters.** In a follow-up, replay the obstacle channels from the next reset with the same height order (cyclic shift six), keeping proprioception live. Compare only through the available donor tape, never padding it. [20/24 reached 16 m and 11/24 reached 24 m](evidence/case/substitution.csv), versus 21 and 17 with their own live readings before the same cutoffs. Replaying the donor's entire motor sequence instead got zero to 16 m. The donor readings include its timing and body interactions. This suggests that a rough external cue can suffice for the first stretch when body feedback is live. It does not establish a learned internal clock.

## When was it acquired?

[On the same 24 starts](evidence/case/summary/history.csv), native flat passes at units 28, 64, 96, 112 and 128 were **24, 24, 5, 0, 0**. Solid hurdle passes were **0, 3, 1, 14, 20**. At 28 adding cues caused every flat run to fail. At 112 every uncued 8 s attempt still reached 16 m before falling. The signature near 7.82 m emerged later. This is evidence of an increasingly specialized policy. It cannot attribute that specialization to distillation, which protected **balance**, and it cannot by itself establish a population trend.

[All variants](evidence/case/summary/results.csv) · [Contact and identity checks](evidence/case/summary/contact.csv) · [Reusable deterministic actor](evidence/case/runner.npz). The main diagnostic used 960 integrations (682,833 commands, 261 CPU seconds) plus six native checks. The motion follow-up used 48 repeat integrations, 48 substitutions and two identity checks. There were no updates to the learner.
