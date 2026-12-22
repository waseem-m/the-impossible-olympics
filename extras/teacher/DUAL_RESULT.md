# A champion that can stand still

[Plan](DUAL.md) · [All six deployments](evidence/dual-exams/summary.csv) · [Paired intervals](evidence/dual-exams/comparisons.csv) · [Every student](evidence/dual-exams/students.csv)

An assisted hurdler could run but usually could not stand still. We asked 12 such students to relearn the stationary commands from their own early policies. Every student's race ability originally came partly from Spring, a different athlete. Each cell counts successes on 576 matched development starts (12 histories × 48 resets). Joint scores require success in separate episodes with the same reset.

| Deployment | Stand | Push recovery | Run | Hurdles | Both stand and race | All four |
|---|---:|---:|---:|---:|---:|---:|
| Unchanged | 1 | 7 | 576 | 424 | 1 | 0 |
| Route to old recovery policy | 572 | 282 | 576 | 424 | 420 | 214 |
| Conditional on stored paths | 576 | 136 | 576 | 424 | 424 | 105 |
| Conditional on student questions | 576 | 233 | 576 | 424 | **424** | 190 |
| Replace output on all tasks | 576 | 117 | 228 | 6 | 6 | 3 |
| Update whole network on all tasks | 576 | 215 | 476 | 127 | 127 | 54 |

A separate output for stationary commands adds 390 weights. Fitting on student questions improved joint stand-and-race success by **73.4 percentage points** against the unchanged parent and **72.6** against replacing the shared output. Paired 97.5% intervals were 63.7–81.9 and 63.2–81.1 points. Both conditional variants fit standing perfectly. The moving branch preserved every trajectory by construction. Questions helped recovery over stored paths, but keeping the whole early recovery policy still won on all-four success. Use that simple route when model size is unimportant.

The 48 fits used 1,572,864 extra training actions and 49,152 updates in total. We evaluated 10,944 distinct episodes, reusing identical routes. The policy sees the ordinary command at reset. This experiment cannot establish mid-stride switching ability or acquisition of hurdling from the student's own history alone.
