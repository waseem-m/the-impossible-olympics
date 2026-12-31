[Report home](README.md) · [Running](running-test.md) · [Study guide](../../docs/tier1/STUDY.html)

> **Historical Tier 1 record.** The original rival result here is 25.0%, with 187 uniform and 180 adversarial shifted finishes. The corrected study reports 21.9%, 189 and 171 on its own panels. See the [V4.1 challenge and transfer checks](../../submission/EVIDENCE.md#act-iii) before citing them. Use the [V4.1 course report](../reports/Impossible_Olympics_Report_20p.pdf) and [current evidence](../../submission/EVIDENCE.md) for the submission.

# 6.4 · Would you rather face a taller bar or a shorter run-up?

Suppose the first jump goes perfectly. You land with one foot forward, the knee flexed and the body already moving into the next stride. Now put the next bar half a metre closer. You may have enough power to go over it but too little room to set up the takeoff. A new height and a new distance challenge different parts of the same skill.

We kept the laws of physics fixed throughout the hurdle experiments. Each athlete raced from 96 new starting poses in four conditions. **Familiar** uses its usual course distribution. **Heights** changes only the height set. **Spacing** moves interior bars without changing their heights. **Both** applies both changes. A matched start keeps the initial body state, height order, first bar, last bar and finish line fixed. A shorter or taller bar still has a physical collision shape.

* **Spring** sees three bars at 6, 13 and 20 m. Heights are 12, 22 and 32 cm in all six orders. Raise every bar by 2 cm or move the middle one by 50 cm either way. The Biped must cross 24 m in 12 seconds and make three legal jumps.
* **Vault** sees seven bars starting at 10 m, initially 10 m apart. Replace 10, 14, 20, 26, 32, 38 and 42 cm by 12, 17, 22, 28, 33, 37 and 41 cm in corresponding order. Shift the five interior bars alternately by 35 cm. The Cat must run 80 m in 30 seconds. Some bars get shorter.

The previous independent exam changed several dimensions at once. These new one-factor comparisons localize the effect of the specified changes. Each uses the athlete's native observation interface and independent legal scoring. Cross-body comparisons also change the body, controller, course, clock and adjudication rules.

## The score and the starts behind it

![Matched wins and losses on a course with a new height, spacing or both](figures/transfer_pairs.png)

**Spring.** Familiar 92/96, heights 93, spacing 69 and both 65. Raising the bars changed qualification by +1.04 percentage points [−4.17, +6.25]. Moving just one bar changed it by −23.96 [−33.33, −14.58]. Spring lost 25 passes and gained two on the spacing change. On the 67 pairs that finished both the familiar and re-spaced courses, it took 0.269 seconds longer on average. That time contrast deliberately conditions on two successes. The shift direction depends on the key and height order. We cannot separately attribute the effect to a shorter or longer approach, a particular leg or a landing error.

**Vault.** Familiar 62/96, heights 62, spacing 61 and both 64. Height alone changed the rate by 0.00 points [−13.54, +13.54]. Yet **46 verdicts changed**. Vault lost 23 familiar successes and gained 23 others. Only 39 passed both. Equal average performance is compatible with very different reliability on the same starts. These paired counts and times are descriptive follow-ups. The intervals resample starts for one fixed actor.

## Living Hurdles

Can a learned course designer do better than a troublesome order chosen in advance? Then, independently, can that designer coach a stronger jumper?

The opponent gets one decision. It reads 17 body measurements at the first command boundary after 1.2 m for Spring or 4.8 m for Vault, before a height is visible. At least 4 m must remain to the first bar. It chooses one of six legal permutations of the same three heights. No wall appears in mid-air. Reconstruction from reset verifies that earlier poses and observations match. The opponent receives one point for preventing a legal finish and zero otherwise. This is a one-decision contextual bandit fitted with discrete PPO.

**Calibrate separately.** A challenge needs possible passes on every layout and a mixture of outcomes. On the 24 calibration starts, changing order altered success on 20 Spring starts and 23 Vault starts. Spring's selected bars stood at 6, 13.5 and 20 m with heights 12, 22 and 32 cm. Vault's selected heights were 16, 28 and 40 cm on bars one, four and seven. The other four heights stayed fixed. Selection used six legal layouts, separate fitting and practice sets, then 96 fresh challenge starts. All 96 reached a decision for each frozen parent.

**First test the rival.** Each cell gives the frozen athlete's legal finish percentage. Lower is better for the opponent. Random averages all permitted orders. Optimized uses the hardest single practice order. The hand rule puts the tall bar first on a slow approach. Reassignment redistributes the learned orders among starts while keeping their frequencies. This asks whether matching an order to a particular runner state mattered.

| Athlete | Random | Ascending | Optimized | Hand rule | Reassigned | Learned |
|---|---:|---:|---:|---:|---:|---:|
| Spring | 38.02 | 27.08 | 37.50 | 31.25 | 33.02 | 25.00 |
| Vault | 64.06 | 61.46 | 61.46 | 61.46 | 62.54 | 63.19 |

Across three Biped rival fits, the reductions versus optimized and reassigned were 12.50 and 8.02 points. The paired 97.5% intervals were [1.39, 23.96] and [1.12, 14.84]. Both stricter family intervals included zero, [−1.04, 26.74] and [−0.37, 16.56]. A simple ascending order was already formidable. The analogous Cat reductions were −1.74 [−17.36, 14.24] and −0.66 [−10.89, 9.83] under the stricter rule. Neither rival met the declared standard for a state-specific advantage.

**Now test the athlete.** Freeze each rival. Start the athlete from Spring or Vault with the same weights for three kinds of further practice. Ordinary sees the familiar distribution. Random chooses among six challenge orders uniformly. Rival chooses among those same six using the athlete's approach. Only the latter pair isolates the assignment mechanism.

Give every continuation 98,304 motor decisions. At the end of each race reward the fraction of consecutive legal hurdles cleared from the start and add one for a valid finish. We train for reliability here. The exhibition ranks legal finishers by time. Speed evidence includes the earlier [competitive reward experiment](results.md). A teacher who improves the number of finishes need not improve the chance of winning.

| Body and practice | Familiar | Heights | Spacing | Both | Facing rival |
|---|---:|---:|---:|---:|---:|
| Biped ordinary | 254 | 251 | 183 | 183 | 152 |
| Biped random | 276 | 283 | 187 | 189 | 126 |
| Biped rival | 248 | 251 | 180 | 177 | 129 |
| Cat ordinary | 181 | 180 | 190 | 197 | 195 |
| Cat random | 181 | 196 | 196 | 184 | 188 |
| Cat rival | 175 | 178 | 179 | 201 | 185 |

Each cell has three matched continuations of **one parent** on 96 starts each. The last column uses separate challenge starts against its own frozen rival. The first four have no opponent. Familiar is primary.

* **Biped rival minus random** was −9.72 points [−21.88, +2.43]. The three paired differences in raw finishes were −20, −10 and +2. Against ordinary practice the mean was −2.08 points [−15.63, +15.62]. The most reliable arm averaged 2.96 consecutive legal jumps, 23.89 m over all starts and 6.89 s among finishes. The rival arm averaged 2.82, 23.57 m and 6.94 s. Bar contacts rose from 2.8% to 13.9%.
* **Cat rival minus random** was −2.08 points [−18.40, +13.89], with +11, −14 and −3 passes. The difference versus ordinary was also −2.08 [−14.58, +9.72]. Random averaged 5.30 consecutive legal jumps, 62.91 m and 20.01 s among finishers. Rival practice averaged 5.19, 61.82 m and 19.89 s. Contacts rose from 34.7% to 37.8%.

We found no convincing gain from adversarial practice on the ordinary test. A difficult opponent can expose a weakness without providing useful practice. A higher score on a secondary layout, such as 201 Cat finishes with both changes, leaves that conclusion intact.

## Can the Cat learn from its previous self?

We sought an earlier competent teacher and a later decline in the **same** career. We screened ten archived 73-input stages on 16 starts and checked nominated pairs on 24 different starts. Two qualified. The fixed order chose the constant-height stage before the other eligible stage. Neither Vault nor Gauge passed the screen. The selected actor reads distance, but its height channel always says 26 cm.

Its inherited checkpoint had 11,599,872 decisions. The actor continued for 1,152 updates to 13,959,168 cumulative decisions. On confirmation, legal finishes fell from 21/24 to 1/24. Keep both frozen. Give the later self four matched continuations per method, each with 32,768 decisions using the ordinary task and reward above. Each actor sees its own states and queries the earlier motor distribution there. PPO ignores the labels, Copy trains the actor solely to match them, and PPO + KL adds half the forward divergence to the PPO loss. All arms still fit a critic.

![Earlier and later Cat and three continuing methods on the ordinary course](figures/rescue.png)

| Entry | Familiar | Heights | Spacing | Both | Starts per column |
|---|---:|---:|---:|---:|---:|
| Earlier self | 75 | 74 | 76 | 77 | 96 |
| Later self | 8 | 11 | 9 | 19 | 96 |
| Continued PPO | 61 | 78 | 46 | 67 | 384 |
| PPO + KL | 273 | 295 | 290 | 304 | 384 |
| Copy | 291 | 311 | 309 | 319 | 384 |

On familiar courses KL plus PPO gained **55.21 points** over continued PPO [45.83, 64.58]. All four practice pairs gained. Copy trailed simply restoring the earlier actor by 2.34 points [−13.54, +8.85], KL by 7.03 [−17.71, +3.39]. A single earlier self can rescue a gait across layouts. The constant gauge rules out learning from accurate height readings in this example. We have one career explicitly selected for a decline and no established advantage over restoration.

## Could hindsight have taught a missing movement?

The earlier Biped study compared 25 actions near the third bar using a different Spring age. On 24 practice cases even the best action per case with perfect hindsight could lift passes only from eight to ten. A single fixed choice achieved ten. We rewound earlier, to gaps of 3.4 and 2.6 m instead of 1.8 and 1.1. For 15 decisions we added either sign of a 0.45 command bias to one of six motors, keeping feedback active and clipping commands. With no intervention that makes 25 options.

The ceiling rose to 16. A fixed positive left-knee correction at 3.4 m already scored 13. On eight courses with the tallest last bar those counts were five, four and zero for hindsight, fixed and original. We required at least six rescues over unchanged **and more than three** beyond the best fixed correction. The latter gap was exactly three. We stopped without fitting a selector or extending this probe to the Cat. A hindsight ceiling measures the available labels on these cases. It grants no such advantage at deployment.

### Why a better ceiling can still fail the test

Read each row as a replay of the same incoming states. The fixed column chooses one correction for the whole row. Hindsight can pick a different one after watching each ending. These are practice scores. Choosing on these starts already gives the fixed correction an advantage.

| Approach and course | Starts | No change | Best fixed | Hindsight |
|---|---:|---:|---:|---:|
| Original gaps, standard | 12 | 4 | 6 | 6 |
| Original gaps, shifted | 12 | 4 | 4 | 4 |
| Earlier gaps, standard | 12 | 4 | 7 | 10 |
| Earlier gaps, shifted | 12 | 4 | 6 | 6 |
| Earlier gaps, both courses | 24 | 8 | 13 | 16 |
| Earlier gaps, tallest final bars only | 8 | 0 | 4 | 5 |

The final row is a subset. It adds no starts. The earlier left-knee correction earned seven standard and six shifted passes, so the same choice reached 13 across both. Of eight potential rescues, five extra finishes were already available without reading the state. All three remaining opportunities appeared on the standard course. Even that counts what *could* be saved with perfect information. A controller facing a new start must infer the right correction **before** seeing the landing.

Try checking this yourself with the [600 alternatives](../../extras/tier1/evidence/alternatives.csv). Group by both course and reset key. For the unchanged total, sum success for choice zero. For a fixed move, first sum by choice, then take the maximum. For hindsight, first take the maximum for each course and key, then sum. Reversing these operations changes the scientific question.

[Design and controls](../../extras/tier1/HURDLES.md) · [Calibration and packets](../../extras/tier1/REUSE.md) · [Paired verdicts](../../extras/tier1/evidence/tables/transfers.csv) · [Earlier decisions](../../extras/tier1/evidence/rewind.json)
