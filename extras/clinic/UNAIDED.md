# More attempts gave little practice at the last hurdle

**Development screening · two historical Academy graduates.** Within a graduate, each arm of the [sensor experiment](APPROACH.md) started with identical motor outputs. Each row with additional PPO practice cost 1,048,576 decisions per graduate. Every test asked for three legally airborne, contact-free jumps and a 24 m finish within 12 seconds. We tested 24 common starts on each of 3301 and 3302. One finish changed a fraction by two percentage points. These are paired classroom observations from two training seeds.

| At the end of practice | First cleared | First two | All three | Finished | Touch | Fell |
|---|---:|---:|---:|---:|---:|---:|
| Frozen | 25 | 1 | 0 | 0 | 34 | 43 |
| Original | 15 | 3 | 0 | 0 | 40 | 45 |
| Original + line | 18 | 2 | 1 | **1** | 37 | 47 |
| Preview | 22 | 2 | 0 | 0 | 38 | 45 |
| Preview + line | 1 | 0 | 0 | 0 | 45 | 44 |
| Full | 2 | 1 | 0 | 0 | 48 | 39 |
| Full + line | 23 | 1 | 0 | 0 | 25 | 45 |

Every denominator is 48. The first three columns are cumulative requirements. Touch and fall can both occur on the same run. The lone pass (3301, 9.234 s) came with 17 opening clearances for that parent and just one for 3302. No practice arm had a finish halfway through. Full + line reduced the contact count but only a single run cleared two. See [separate parents and checkpoints](evidence/approach/summary.csv) and [all 648 exams](evidence/approach/starts.csv.gz). The independent, unassisted teacher Spring ran its own 24 exams once and finished 21.

## Did the extra resets buy useful practice?

| Training across six runs per group | Decisions | Restarts | Bar contacts | Falls | Clean proxies |
|---|---:|---:|---:|---:|---:|
| Original reward | 6,291,456 | 11,136 | 10,430 | 7,705 | 3,449 |
| Line package | 6,291,456 | 16,819 | 10,775 | 2,992 | 3,784 |

The package includes pace, bonuses and ending a training race on a first contact. It produced **51% more restarts** and only **9.7% more proxy crossings**. Restarts exclude initial lane creation and include resets at practice boundaries. Contacts count distinct bars struck per episode. A proxy is the training environment's rough crossing test. An early reset can remove a future fall from the log, so the apparent training fall reduction has no direct interpretation as better balance. At evaluation the race continued under the standard rules. [Counters per half](evidence/opportunities/counters.csv) · [Audit](contacts.py) · [Optimisation budget](evidence/approach/ledger.csv)

Across both graduates the six methods together consumed 12,582,912 extra decisions and 11,652 CPU seconds. They do not give evidence that wider inputs or this reward package alone fix acquisition. The low count of consecutive jumps, even where the first jump succeeds frequently, motivates checking the **states visited after a jump**. This experiment cannot isolate exploration from the reward or starting controller. Its duration also places no upper bound on what longer PPO training could do.

A separate [apprenticeship](APPRENTICE.md) using just the original sensors scored 28/48 from fixed demonstrations and 41/48 from asking the teacher on the student's own states. It cost a quarter as many **new** decisions plus one expert label per decision and the prior cost of the specialist. This supports testing distribution shift and transfer. Comparing those totals as if both trainers had equal information would be misleading. We retained the [larger supervised replication](TRANSFER.md) and [starting-policy control](HEAD_START.md) without expanding the unsuccessful unaided screen.

## Checks

Run `./run -m clinic.replicate approach` and `./run -m clinic.contacts` from `extras/`. Each of 96 independent replays for both Original conditions reproduced the exact pose trace after removing all 413 extra input columns. The [register](evidence/approach/roster.csv) identifies all 12 tested actors. The practice-counter audit also checks the full published legal prefix counts for both pilot studies. With the raw runs available, `./run -m clinic.contacts --from-logs results/clinic` produces the counter evidence in a clean copy.
