# The Impossible Olympics
## Robust reinforcement learning in running and hurdles

> **Historical Tier 1 record.** These original studies keep their own test panels and scoring rules. Use the [V4.1 course report](../reports/Impossible_Olympics_Report_20p.pdf) and [current evidence](../../submission/EVIDENCE.md) for the submission.

**The Olympians · University of Haifa · Reinforcement Learning**

**Version 1.2 · evidence through 23 December 2026, 05:04:20 Jerusalem (03:04:20 UTC)**

[Print edition](The_Impossible_Olympics_v1.2.pdf) · [Rebuild](PRINT.md) · [Previous edition](The_Impossible_Olympics_v1.1.pdf) · [Revision register](versions.md) · [Changes](maintenance.md#changelog)

## Executive summary

**How can a trained athlete keep performing when conditions change?** In running, a motor can lose power in the middle of a stride. In hurdles, the next bar can be taller or closer than expected. We use reinforcement learning to train motor policies in a physical simulator. A runner earns distance. A hurdler has to finish legally. Both need a test that reveals what went wrong.

**Running.** The Earth specialist led the Cat group over five changing events. Yet when the weak leg lasted the entire 20 seconds its mean distance was just 0.47 m. Static exposure produced 60.00 m in that test. The result depends on how long a challenge lasts. [The full comparison](running-test.md) includes every seed and fall, plain Earth speed, recovery and an opponent who can choose the timing.

**Hurdles.** Spring finished 92 of 96 familiar courses and 93 when bars rose by two centimetres. When the middle bar moved half a metre it finished 69. The Cat called Vault kept the same 62 finishes after the height change, but 46 starts switched verdict. [Matched tests](hurdle-test.md) expose failures hidden by averages.

**Can the athlete improve?** We trained adversarial opponents and asked whether they made useful coaches. No tested rival established a reliable advantage for ordinary performance. A different kind of coach, an athlete's own earlier policy, often helped restore an established skill. Copying and free rollback were strong controls. The strongest evidence for acquiring a missing skill here involved an external expert.

| Question | Strongest evidence at this cutoff | Interpretation |
|---|---|---|
| Does practising surprises help? | The gain specific to a motor change went from +2.45 m in eight pairs to −0.29 m in 16 fresh pairs. | The apparent advantage did not replicate. |
| What counts as swimming? | Changing the rewarded point increased mean whole-body travel by 6.31 m over five paired fits. | A point on a turning body can move without equivalent transport. |
| Can an athlete retain an earlier skill? | Coach 384/384 on standing, Plain 90/384 and Recent 195/384 across 16 training seeds. | Strong evidence for retaining the protected skill. |
| Does that make a better hurdler? | Coach 239, Plain 8, Direct 276, Progressive 297 out of 1,536 standard races. | Better than the same schooling without coaching on a secondary measure. Both primary race comparisons remain inconclusive. |
| Is a stepwise education worth its cost? | In 16 matched blocks the original Academy finished 8/1,536 races legally. Direct practice finished 100. | Under this timetable, the lessons did not pay for the full-race practice they displaced. |
| Can an athlete recover? | On two courses, Late Spring with continued PPO finished 484/768. Copy reached 659, PPD 661 and ordinary KL 677. | See also four separately screened declines in [6.2](recovery.md). PPD did not establish superiority. |
| How much does graduation time matter? | The same Spring career passed 11, 137 and 75 of 144 at the matched, selected and final marks. | A selected athlete and a matched training strategy answer different questions. |
| Can a runner combine skills under unannounced changes? | Teacher plus PPO reached 32.21 m on the medley versus 26.48 for PPO. Across changes it lost 1.10 m. | Two practices, one parent. Strong example of a trade-off. No overall robustness win. |
| Can a student acquire a missing skill? | With advice from Spring, Academy graduates went from 4 to 427 legal finishes in 576 starts. | An external expert supplied new knowledge. This is imitation learning. |
| Can a rival generalize? | Timing a fault from movement beat a fixed timer by 7.79 m against Relay and lost against Switch. | A trained rival can exploit one runner. Mixed practice or remembered decisions can protect its first skill while learning a second. |

**What changed since version 1.1?** The recovery controls and independent-career screens now have final results. Six new specialist histories missed the early threshold. Four separately selected curriculum regressions show conditional recovery. Direct and Progressive remain essential comparisons. The new experiments distinguish fast running, survival, legal qualification and slower performance loss.

## Reading paths and contents

| For this purpose | Read |
|---|---|
| Start with the two sports | [Changing laws](running-test.md) · [Height and spacing](hurdle-test.md) · [When a teacher helps](recovery.md) |
| Compare all hurdlers fairly | [One common examination](common.md) · [Every fresh student and learning curve](curves.md#fresh-students) |
| Explain the project in one sitting | [1–2 · Questions, bodies, sports and rules](worlds.md) → [3 · Meet the athletes](athletes.md) → [4 · Methods and self-distillation](methods.md) |
| Prepare for technical questions | [5 · Experiments, controls and ablations](experiments.md) → [6 · Results, learning curves and costs](results.md) → [7–8 · Conclusions and presentation](conclusions.md) |
| Find a decision or research idea | [A · Work in flight and future roadmap](roadmap.md) · [Interim scores by seed](interim.md) |
| Decode an identifier | [B1 · Named roster and family trees](roster.md) · [B2 · All 342 specialist fits](ledger.md) · [B3 · Glossary, equations and implementation](reference.md) · [B4 · Research sources](reading.md) |
| Trace or refresh an experiment | [C1 · Experiment index](index.md) · [C2 · Protocol catalogue](catalog.md) · [Revision register](versions.md) · [Maintenance, pending results and changelog](maintenance.md) |

**For December 31**, use the [ten-minute sequence](conclusions.md#december-31), the [study guide](../../docs/tier1/STUDY.html) and the [classroom player](../../docs/tier1/OPEN.html). The historical [partial tables](interim.md) remain available for comparison with the complete conclusions.
