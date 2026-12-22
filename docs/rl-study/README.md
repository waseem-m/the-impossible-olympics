# The Impossible Olympics
## How training changes what an artificial athlete can do

**The Olympians · University of Haifa · Reinforcement Learning**

**Version 1.1 · evidence through 23 December 2026, 01:14:40 Jerusalem (22 December, 23:14:40 UTC)**

[Print edition · 85 pages](The_Impossible_Olympics_v1.1.pdf) · [How to rebuild](PRINT.md)

[Previous edition](https://github.com/waseem-m/the-impossible-olympics/blob/6434db5787bb009d3eb4316641d7e66e5fe09009/docs/rl-study/README.md) · [Revisions and cutoff](versions.md) · [What changed](maintenance.md#changelog)

## Executive summary

**Can an athlete teach itself a skill it needs to win?** In the [Blind Medley](https://github.com/waseem-m/the-impossible-olympics/blob/a108fe4ae27ebea5d4d42d7ccc7f1f69d414ce1b/extras/surprise/films/The_Blind_Medley.mp4), the teacher is an earlier version of the same biped. It can read gravity and friction. The student has to figure out what to do from recent movement. On a course that suddenly changes from Earth to Moon to ice and back, the student stayed upright 17 times in 32 attempts. The same learning algorithm without the teacher survived zero. Then we checked all four changed events. The student stayed upright more often but travelled less far.

That distinction runs through the project. A policy turns observations into motor commands. Most of our athletes learn by proximal policy optimization (PPO). Some also copy earlier actions, receive outside advice or compete against an opponent that learns when to weaken a leg. Each comparison below stays within one task, budget and scoring rule.

| Question | Strongest evidence at this cutoff | Interpretation |
|---|---|---|
| Does practising surprises help? | The gain specific to a motor change went from +2.45 m in eight pairs to −0.29 m in 16 fresh pairs. | The apparent advantage did not replicate. |
| What counts as swimming? | Changing the rewarded point increased mean whole-body travel by 6.31 m over five paired fits. | A point on a turning body can move without equivalent transport. |
| Can an athlete retain an earlier skill? | Coach 384/384 on standing, Plain 90/384 and Recent 195/384 across 16 training seeds. | Strong evidence for retaining the protected skill. |
| Does that make a better hurdler? | Coach 239, Plain 8, Direct 276, Progressive 297 out of 1,536 standard races. | Better than the same schooling without coaching on a secondary measure. Both primary race comparisons remain inconclusive. |
| Is a stepwise education worth its cost? | In 16 matched blocks the original Academy finished 8/1,536 races legally. Direct practice finished 100. | Under this timetable, the lessons did not pay for the full-race practice they displaced. |
| Can an athlete recover? | On two courses, Late Spring with continued PPO finished 484/768. Copy reached 659, PPD 661 and ordinary KL 677. | An earlier self helped one career recover. Independent specialists often never reached its earlier standard. |
| How much does graduation time matter? | The same Spring career passed 11, 137 and 75 of 144 at the matched, selected and final marks. | A selected athlete and a matched training strategy answer different questions. |
| Can a runner combine skills under unannounced changes? | Teacher plus PPO reached 32.21 m on the medley versus 26.48 for PPO. Across changes it lost 1.10 m. | Two practices, one parent. Strong example of a trade-off. No overall robustness win. |
| Can a student acquire a missing skill? | With advice from Spring, Academy graduates went from 4 to 427 legal finishes in 576 starts. | An external expert supplied new knowledge. This is imitation learning. |
| Can a rival generalize? | Timing a fault from movement beat a fixed timer by 7.79 m against Relay and lost against Switch. | A trained rival can exploit one runner. Mixed practice or remembered decisions can protect its first skill while learning a second. |

**What changed since version 1.0?** All seven matched schedules, the doubled-budget study and the cue diagnosis are complete. The early Coach lead over Direct reversed in the complete sample. In a separate common examination that ordering changed again when every student got equal validation opportunities. The audit traced inherited practice and selection, checked physical equivalence and found that six fresh careers failed to reproduce Spring's early competence. The [common exam](common.md) shows exactly which comparisons remain fair.

**The central lesson.** First ask whether the athlete ever demonstrated the skill. Protecting a known command, recovering a former performance, combining several situations and acquiring a genuinely new capability need different tests. The clearest acquisition gains here used an outside expert. The strongest evidence for self-teaching concerns retention. The Blind Medley gives a promising example of combining skills and a reason to measure speed alongside survival.

## Reading paths and contents

| For this purpose | Read |
|---|---|
| Compare all hurdlers fairly | [One common examination](common.md) · [Every fresh student and learning curve](curves.md#fresh-students) |
| Explain the project in one sitting | [1–2 · Questions, bodies, sports and rules](worlds.md) → [3 · Meet the athletes](athletes.md) → [4 · Methods and self-distillation](methods.md) |
| Prepare for technical questions | [5 · Experiments, controls and ablations](experiments.md) → [6 · Results, learning curves and costs](results.md) → [7–8 · Conclusions and presentation](conclusions.md) |
| Find a decision or research idea | [A · Work in flight and future roadmap](roadmap.md) · [Interim scores by seed](interim.md) |
| Decode an identifier | [B1 · Named roster and family trees](roster.md) · [B2 · All 342 specialist fits](ledger.md) · [B3 · Glossary, equations and implementation](reference.md) · [B4 · Research sources](reading.md) |
| Trace or refresh an experiment | [C1 · Experiment index](index.md) · [C2 · Protocol catalogue](catalog.md) · [Revision register](versions.md) · [Maintenance, pending results and changelog](maintenance.md) |

**For December 31**, start with the [15-minute sequence](conclusions.md#december-31). Each demonstration has a group result and a caveat. The [historical interim table](interim.md) is superseded and preserved. The cutoff excludes the later control and replication exams.
