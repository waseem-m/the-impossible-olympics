# A racing network rediscovers standing

On four historical Academy careers, one small change recovered standing on **96/96** attempts, improved push recovery from **3/96 to 44/96** and preserved every tested running and hurdle trajectory of the selected racing actor. Recovery ranged from 8/24 to 12/24 across those students. Simply attaching an entire old recovery network scored 42/96. The small numerical difference between 44 and 42 is weak evidence. The extra output uses only **390** parameters per student versus another **8,710** for a full policy.

This is a [consolidation test](QUERIES.md) across commands from reset. It uses historical weights from the same individual. A stationary request selects a second trainable layer on top of the racing sensor features. Its moving commands still use the original output. Preserving movement is an engineering guarantee. Learning to stand and recover from those features is the empirical finding. The same clock, observation bits, body and race examiner are used throughout.

| One policy per student unless specified | Stand /96 | Recover /96 | Run /96 | Race /256 |
|---|---:|---:|---:|---:|
| Original graduation | 0 | 3 | 52 | 10 |
| Best selected race checkpoint | 0 | 3 | 68 | 26 |
| End of corresponding lesson | 96 | 42 | 50 | — |
| Previous mixed archive student | 96 | 32 | 59 | 3 |
| Two networks, old standing actor | 96 | 18 | 68 | 26 |
| Two networks, old recovery actor | 94 | 42 | 68 | 26 |
| Teacher paths, whole actor | 96 | 27 | 43 | 9 |
| Teacher paths, common output | 96 | 25 | 33 | 3 |
| Teacher paths, extra output | 73 | 21 | 68 | 26 |
| Student questions, whole actor | 96 | 33 | 47 | 5 |
| Student questions, common output | 96 | 34 | 43 | 5 |
| Student questions, extra output | **96** | **44** | **68** | **26** |

In each condition the first round follows the old teacher. Afterwards, either continue along its path or ask what the old teacher would do at the student's own positions. For the extra output, recovery rose from 21 to 44 with questions. The common output has the same number of fitted parameters and lost 21 race passes with questions. Fitting the entire actor also lost 21. Different learning rates limit the comparison to the whole actor.

One career, Revisit 3301, accounts for **25 of the 26** checkpoint race finishes. Academy 3301 accounts for the other. This screen has two paired training seeds, four careers and many correlated starts. It identifies a way to store a missing skill. It cannot rescue a skill the original athlete rarely displayed. The [next comparison](DUAL.md) starts with graduates after an externally supervised racing lesson and tests joint competence with each student's own old teachers.

## Audit

Every fitted student used 32,768 new decisions with the same number of labels, with 262,144 label presentations over 1,024 steps interleaved with collection. The 24 fits used 786,432 new decisions. The initial archive and old careers are shared prior costs. The examiner produced 6,272 scores from 4,400 distinct simulations. Identical policies have identical execution for a fixed command and start. We reused those scores and checked the command bits at reset plus during every action of an independent first-start replay. Native collision checks cover each distinct first racing start. Between-sample interpolation checks cover every legal finish.

* [Per-career scores](evidence/recall/scores.csv) · [compressed trial records and pose fingerprints](evidence/recall/starts.csv.gz) · [training curves](evidence/recall/training.csv) · [actor and cost records](evidence/recall/lineages.json)
* From `extras/`, run `./run -m teacher.report_card` to recheck weights, lineages, routing, exact movement equality, denominators and all scores. Add `--replay 4` to reconstruct all 4,400. Reproduce the study from the published archive with the commands below. Choose an empty output root.

```bash
./run -m teacher.questions results/redo/questions --workers 4
./run -m teacher.recall results/redo/questions results/redo/recall --workers 4
./run -m teacher.report_card --pack results/redo --out results/redo/packet
```
