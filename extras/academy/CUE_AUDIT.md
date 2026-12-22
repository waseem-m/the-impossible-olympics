# A runner can react to a command it never learned

**Post-study diagnostic, 21 December 2026.** The [planned command comparison](ADDITIONAL_CHECKS.md) measures what changes when the same policy and starting body get different instructions. This additional code check asks whether a first-action change alone establishes that a student learned the meaning of the instruction.

## The first action

On the first step, the body is exactly at home. The two observations differ only at index 18, the stay request. We recomputed both first actions from the 112 public graduates at all 24 command starts. All 2,688 mean absolute gaps agreed with the [published pairs](evidence/signals/starts.csv) to within 0.00000001.

| Coach | First action changed | Stayed successfully | Passed both tests |
|---|---:|---:|---:|
| Direct | 384 | 0 | 0 |
| Progressive | 384 | 0 | 0 |
| Academy | 362 | 55 | 7 |
| Mixed | 360 | 21 | 0 |
| Refreshers | 384 | 97 | 17 |
| No vertical | 376 | 36 | 13 |
| Running first | 384 | 0 | 0 |

Each row is 16 training seeds × 24 starts. A change means a strictly positive difference in at least one of the six clipped first-action components. The test for staying requires a steady, upright finish within 60 cm of home for the last 0.4 s. The test for going requires staying up and moving at least 6 m forward by 3 s. Each start has both trials. Some inputs change after the first decision as the trajectories separate.

## Why the control matters

Direct and Progressive only trained on forward tasks. Their stay input and station displacement were always zero. For a linear layer, the derivative with respect to one input weight is the arriving derivative times that input. The two corresponding actor columns therefore receive zero data gradient. With this optimizer they remained exactly at their original, nonzero random values. The rest of each network learned on the track. Setting a previously unused input to one then changes the first hidden layer and can alter motor commands.

The [initialization record](evidence/cue-initial.csv) identifies each original checkpoint and its four relevant first-layer columns. We checked the full initial file hashes across all seven coaches in each training block. At both halfway and graduation the exported mean actors give the following counts.

| Policy input | Never enabled, unchanged | Enabled, changed |
|---|---:|---:|
| 18 and 19, stay and station displacement | 32 / 32 in each column | 80 / 80 in each column |
| 20 and 21, vertical request and countdown | 48 / 48 in each column | 64 / 64 in each column |

No vertical joins Direct and Progressive in the second row. In both rows, counts refer to students, with the same tally at both checkpoints. Matching hashes establish equality at the sampled checkpoints. Changes in other layers also affect output. Even a changed input column cannot prove a useful skill.

**Interpretation.** All 768 Direct and Progressive pairs showed a motor response, yet none passed the stay test. These graduates have no prior station mastery to forget. Assess forgetting only where acquisition was observed. The primary forward race keeps all four commands at zero, so these untrained columns make no direct contribution to the primary race. New station training in the separate transfer branches can update them. No input, checkpoint, reward or ruling was changed for this check.

## Recheck

From `extras/`, run `./run -m academy.cue_check`. The command verifies the public actors against recorded column hashes and recomputes first actions. To regenerate the initial hashes from all raw initializations in the training archive, supply `--archive results/academy/new-initial.csv` and compare that file with `academy/evidence/cue-initial.csv`. On a clean checkout only seed 3301 has its full initial mean published. For the other seeds, the reference for equality is the archived column hash.

[Observations](environment.py) · [Exposure](evidence/confirm-ledger.csv) · [Diagnostic code](cue_check.py) · [Matched trials](signals.py)
