# Reusing the races the rival already paid for

**Development study registered before scoring the main comparison** · [Design](FEEDBACK_BUDGET.md) · [Who knew what](evidence/budget/fits/ledger.csv) · [Scores](evidence/budget/primary/means.csv) · [Contrasts](evidence/budget/primary/contrasts.csv)

The original PPO rival can **improve its decisions using only its own old scores**. The runner covered an average of 37.69 m against the parent and 36.93 m against its Notebook student. All 12 students beat their own parents on average. The gap of 0.76 m has a paired 98.33% interval from 0.27 to 1.24 m. A rival that received 320 *more* PPO rollouts left 36.95 m. The latter two point estimates are close. We did not test equivalence.

## What counts as a new observation?

The game is deterministic given the runner, reset and announcement time. Repeating a pair can provide another gradient but need not teach the rival an unobserved consequence. A parent had received 9,992 terminal scores on average. These covered **2,429 unique pairs out of 16,128**. Another 39,889 observations via continued PPO added only 318 unique pairs on average. This is one answer to the question about exploration. A large number of rollouts need not produce many new observations in a finite game.

For each reset, take the times scored by that parent in its actual training. Compare an earlier call against waiting through the remaining *known* calls. The last recorded distance supplies a fallback. The student gets no comparison on a reset with fewer than two known choices. Hidden poses, costs and gradients are suppressed. Notebook gave about 1,661 useful decision readings per pass over 723 comparable resets. The student returns to the full game at deployment. The [tests](test_notebook.py) poison unobserved cells with missing values and verify unchanged training, compare an explicit three-choice example, and recover the full-menu update when every choice is visible.

We use reset identity offline to group repeated observations. This works because every timing alternative before the warning has the same prefix. Identifying and keeping records from identical states is itself a useful capability. The policy never observes the reset label as an input. The restricted waiting law can be biased toward states already favoured by the parent. This is an information control inside a previously generated simulator table. It does not demonstrate savings in the original physical simulation bill.

## All 96 students

Each method starts from the original PPO weights. Every row uses 12 paired seeds. For each pair of allocations we also optimized the exact expected cost over the **same** restricted choices and poses. Distances are metres left to Relay. Lower is better. The full-information row is an already frozen reference from the [first comparison](RESULTS.md).

| Allocation | Unique additions per parent | Feedback, choose | Direct gradient, choose | Feedback, sample | Direct gradient, sample |
|---|---:|---:|---:|---:|---:|
| Notebook | 0 | 36.93 | 37.58 | 38.31 | 37.59 |
| Continued PPO's new pairs | 318 | **36.60** | 37.33 | 38.26 | 37.34 |
| Random unseen pairs | 318 | 36.92 | 37.55 | 38.40 | 37.57 |
| Near the most frequent call | 318 | 36.97 | 37.58 | 38.40 | 37.58 |
| All choices | 13,699 | **36.30** | 37.30 | 40.24 | 37.31 |

The continued menu depends on running another PPO optimization, which can choose informative pairs. The other two menus learn just how many pairs to add, never which pairs the continuation selected. We drew unique new pairs. No additional outcomes were consulted to decide where to look. Counting requested answers and the work needed to discover the questions separately is essential.

| Registered comparison with feedback | Metres cut | Paired 98.33% interval | Positive seeds |
|---|---:|---:|---:|
| Notebook vs its original PPO parent | +0.759 | +0.265 to +1.241 | 12/12 |
| Continued menu vs the final PPO actor that collected it | +0.354 | −0.155 to +0.832 | 10/12 |
| Nearby times vs random unseen choices | −0.047 | −0.426 to +0.339 | 4/12 |

There is no clear advantage of teaching from the continuation over the final PPO rival that generated those observations. Nor do nearby calls beat random ones. The strongest result is the value of **reusing existing returns**. As in the main study, this is a result for the more likely action at each decision. Stochastic play with uncalibrated probabilities reverses the ordering with the direct gradient.

## Integrity and cost

The [frozen masks and policies](evidence/budget/fits/receipt.json) came before any research field scores were read. These are three secondary contrasts on the same 1,024 resets, separately corrected with 24,000 paired crossed draws. Table, parent and simulator lineage are shared. The 192 live reproductions on the first two reset keys agreed in their actions, full position digests, recovery and distance, costing 147 process seconds. The RTX 5090 fit 96 actors in 9.745 seconds. Rebuilding under the same software and device reproduced every weight and training trace exactly.

All students do 256 optimizer updates, with 3,932,160 padded positions. For Notebook about 425,131 presentations per fit contain usable decisions. The other partial menus give about 506,000. They have fewer useful readings than the full table. The gradient of an unknown reading is zero. More informative practice and more total arithmetic are different costs.

## Fresh 192-start repeat

All 12 parent families were already fixed. On [192 different Relay starts](evidence/budget/repeat/contrasts.csv), Notebook's average benefit was **0.36 m** with seven positive and five negative seed means. Continued feedback beat extra PPO by 0.34 m. Replacing randomly selected extra scores by neighbouring ones changed the mean by 0.06 m. The exact gradient on the Notebook pairs did 0.48 m better than Notebook. These are descriptive checks on the same fitted actors. The case for using old experience survives as a practical possibility. The first block's unanimity and effect size did not transfer.

The [full-information student](evidence/cut/repeat/effects.csv) retained positive mean advantages of 0.97 m over the parent, 0.44 over extra PPO and 0.24 over the direct gradient. With [family-specific thresholds selected in practice](CUT.md), these became 0.80, 0.18 and 0.34 m. Both checks reuse the same simulation table, with no new training or selection.
