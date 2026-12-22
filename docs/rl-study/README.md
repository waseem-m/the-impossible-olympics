# The Impossible Olympics
## How training changes what an artificial athlete can do

**The Olympians · Waseem Mousa and Doaa Kaadan · University of Haifa · Reinforcement Learning**

**Version 1.0 · 22 December 2026 · 15:29 Jerusalem (13:29 UTC)**
Base `d805d68` · Academy extension `c2eb802` · [all eight source revisions and evidence boundaries](versions.md)

## Executive summary

Imagine telling a runner to go as far as possible. It wins on ice by sliding upside down. You make the judging stricter. Now an athlete that clears three hurdles sometimes falls on the same stretch of empty ground. What skill did the training actually reward?

We used simulated athletes to study **what changes when we alter practice, rewards, information and access to past experience**. A policy converts observations into motor commands. Most athletes learn by proximal policy optimization (PPO). In one event a second policy learns just one decision, when to weaken a runner’s leg. The bodies, scoring rules and training budgets differ across studies. Each comparison below stays within its own experiment.

| Question | Strongest evidence at this cutoff | Interpretation |
|---|---|---|
| Does practising surprises help? | The gain specific to a motor change went from +2.45 m in eight pairs to −0.29 m in 16 fresh pairs. | The apparent advantage did not replicate. |
| What counts as swimming? | Changing the rewarded point increased mean whole-body travel by 6.31 m over five paired fits. | A point on a turning body can move without equivalent transport. |
| Is a stepwise education worth its cost? | In 16 matched blocks the original Academy finished 8/1,536 races legally. Direct practice finished 100. | Under this timetable, the lessons did not pay for the full-race practice they displaced. |
| Can an athlete retain an earlier skill? | All eight scored Memory Coach students retained the stand test on 24/24 starts each. Plain scored 44/192 overall. | Strong interim retention signal. Race performance varies sharply by training seed. |
| Can a student acquire a missing skill? | With advice from Spring, Academy graduates went from 4 to 427 legal finishes in 576 starts. | An external expert supplied new knowledge. This is imitation learning. |
| Can a runner teach itself? | On two courses, a later Spring checkpoint plus ordinary PPO finished 63.0%. Learning from earlier Spring via PPD yielded 86.1%. | Strong recovery within one athlete’s history. Simple copying reached 85.8%. |
| Can a rival generalize? | Timing a fault from movement beat a fixed timer by 7.79 m against Relay and lost against Switch. | A trained rival can exploit one runner. Mixed practice or remembered decisions can protect its first skill while learning a second. |

**The central lesson.** A good training score, a legal finish and a transferable skill can come apart. Decide which you want, test it directly, and identify where any extra knowledge came from. The clearest evidence for self-teaching is recovery of previously demonstrated competence. The most convincing acquisition result uses another athlete. Whether a conventional Academy plus memory beats direct practice across fresh seeds is still open.

## Reading paths and contents

| For this purpose | Read |
|---|---|
| Explain the project in one sitting | [1–2 · Questions, bodies, sports and rules](worlds.md) → [3 · Meet the athletes](athletes.md) → [4 · Methods and self-distillation](methods.md) |
| Prepare for technical questions | [5 · Experiments, controls and ablations](experiments.md) → [6 · Results, learning curves and costs](results.md) → [7–8 · Conclusions and presentation](conclusions.md) |
| Find a decision or research idea | [A · Work in flight and future roadmap](roadmap.md) · [Interim scores by seed](interim.md) |
| Decode an identifier | [B1 · Named roster and family trees](roster.md) · [B2 · All 342 specialist fits](ledger.md) · [B3 · Glossary, equations and implementation](reference.md) · [B4 · Research sources](reading.md) |
| Trace or refresh an experiment | [C1 · Experiment index](index.md) · [C2 · Protocol catalogue](catalog.md) · [Revision register](versions.md) · [Maintenance, pending results and changelog](maintenance.md) |

**For the December 31 talk**, start with the [15-minute sequence](conclusions.md#december-31). Use the matched results in Section 6 for claims. Use individual athletes to illustrate the mechanism. The [interim table](interim.md) is a dated snapshot and will not change when training finishes.
