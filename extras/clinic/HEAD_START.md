# What did the Academy contribute to the apprenticeship?

**Separate transfer test, 22 December 2026.** [The first two graduates](APPRENTICE.md) suggested that asking Spring for actions at the student's actual positions could teach hurdles quickly. But perhaps the same short lesson could teach even a random policy. Set this comparison before grading [the 12 later graduates](TRANSFER.md). Their Academy training and the original teaching conditions remain untouched. Both older pilot results are already known.

## Controls

Keep the demonstrated **Questions, original observations** method. Start from three sets of mean weights for each student.

* **Fresh** gets the exact initial random weights of its historical career. Publish the numeric mean tensors and verify initialization against the original training ledger.
* **Direct** gets its own 128 units of full race practice. Use the historical PPO control with that same initialization.
* **Academy** gets its own 128 units of sequential training. Reuse the actual Questions run and grades. No additional practice.

Initialize a new Adam optimizer in each case. The teacher is always the frozen specialist Spring. After the first round, changed student states can change labels. Match the reset-key generator, query budget (262,144 actions and labels), sampling indices, 7,168 updates and original sensors. Require identical label hashes on the first teacher-only round. Prove that the new wrapper reproduces a historical Academy teaching checkpoint before launching. At deployment remove all extra sensor weights. Grade unassisted with the same 2 ms independent examiner. No later policy or extra test input.

First confirm feasibility on pilots 3301 and 3302 with 425004–425027. Score round 0, 4, 8, 16 and 32. Then run Fresh and Direct on **every** 3305–3316 student, same 430000–430047 starts as the already assigned comparison. Stop on technical discrepancies and resolve them before interpreting. Publish all scores despite failures.

## Two questions

At the final round compare Academy minus Fresh and Academy minus Direct legal completion, paired on students and starts. Give descriptive crossed intervals with 24,000 draws and 1.25% and 98.75% quantiles (RNG 643821). Report each cohort separately. Show trapezoidal area over the original five checkpoints by actual decision spacing, consecutive jumps, contacts, falls, paired race wins including legal ties and double failures, and legal time in jointly successful trials. None of these additional tests enters the original three-contrast family.

Fresh has **12,582,912 fewer** prior learner decisions. Direct and Academy match prior training decisions, with different task exposure. Every student benefits from the same external expert. Even an excellent Fresh score would leave that cost in place. The number of historical initializations is small. An interval containing zero cannot establish equivalence. This measures transfer under supervision, separate from teacher-free transfer, retention or learning from one's own experience. The [source classification](../../METHODOLOGY.md) and original [expert supervision protocol](APPROACH.md) apply.
