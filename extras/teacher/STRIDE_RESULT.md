# Spring beats its own finishing move

**Development test of improvement · 22 December 2026** · [Design fixed before training](OVERTIME.md) · [Scores](evidence/stride-exam/summary.csv) · [Every head-to-head](evidence/stride-exam/comparisons.csv) · [Uncertainty](evidence/stride-exam/primary.csv)

Spring learned a finishing move from a later version of itself. For 5.504 seconds the two runners had identical actions, postures and trajectories. What followed made a measurable difference. A student that doubled the learned output adjustment beat the actual handoff **639 to 22**. That is a big change in who wins. The typical finish-line difference was only **26 ms**. A runner that averages both versions still finished more often.

## What changed at 5.504 seconds?

Early is the historical hurdle specialist at update 1,280 of its last training phase. Late is the same career at 1,792. The teacher switches from Early to Late when the existing time sensor reaches 5.504 s. For each of eight disjoint training sets, freeze Early's features and fit a second motor output to the teacher's executed commands. Early's original output stays in charge until the cue. Leave it untouched. For the second output only, try the previously selected **2 ×** change in its weights and biases from Early. Execute clipped motor commands as usual. This is extrapolation in parameter space, without doubling a motor's force or changing the course.

A competing 390-parameter readout simply copies Late's last layer. This tests whether it helps to fit those outputs on Early's representation. The full handoff uses two complete networks in storage. It needs just one forward pass at each decision. Each learned or transplanted student stores 31,436 mean parameters, compared with 62,092 for a pair and 31,046 for a single original.

## The same 48 poses on each course

| Controller | Standard | Higher and respaced | Overall | Mean legal time |
|---|---:|---:|---:|---:|
| Early | 42/48 | 37/48 | 82.3% | 7.201 s |
| Late | 24/48 | 38/48 | 64.6% | 7.428 s |
| Average of both actions throughout | 42/48 | **48/48** | **93.8%** | 7.409 s |
| Full handoff | 44/48 | 37/48 | 84.4% | 7.160 s |
| Late's transplanted output | 44/48 | 37/48 | 84.4% | 7.193 s |
| Fitted student, eight practice sets | 353/384 | 296/384 | 84.5% | 7.162 s |
| Doubled change from Early | **364/384** | 296/384 | **85.9%** | 7.127 s |

The legal means use different subsets. To ask which is faster, pair both controllers on the same course, start and practice set. A legal run beats any disqualification. Among legal runs, lower time wins on a 2 ms clock. Each win scores +1, each loss −1, and both kinds of tie score zero.

| Test | Wins | Losses | Legal ties | Both failed | Median when both finished | Mean score, 98.33% interval |
|---|---:|---:|---:|---:|---:|---:|
| Fitted vs Early | 639 | 7 | 3 | 119 | −32 ms | +0.823 [0.714, 0.915] |
| Fitted vs transplant | 639 | 8 | 2 | 119 | −28 ms | +0.822 [0.719, 0.910] |
| Doubled vs handoff | 639 | 22 | 3 | 104 | −26 ms | +0.803 [0.681, 0.901] |

All eight practice sets gave positive net wins for each scheduled comparison. The intervals resample **eight training sets and 48 reset vectors**, preserving both courses and the pairing. These are 768 paired races, **one historical career** and two layouts. The three intervals are adjusted within this family. The observed two-point completion guard passed in each comparison. This guard is descriptive. A lower bound on the difference in reliability has not been established.

## Where the apparent victory ends

* **Teaching by itself.** The fitted output lost to the actual handoff 184–412, with a median deficit of 4 ms when both finished. Fitting alone did not beat the 5.504 s teacher. Increasing the fitted change was a separate, training-selected intervention. Comparing extrapolation against equally extrapolated, unfitted outputs remains important for attribution.
* **Reliability.** The doubled output finished 60 fewer races in 768 pairings against the simple action average, despite winning the speed contest 544–214. It failed the completion guard against that stronger reliability baseline. It cannot be called the best in every sense.
* **Timing.** The 11 early failures on the shifted course all made contact by 5.504 s. All 88 failures there across doubled outputs already had contact too. All six Early contacts on the standard course occurred later. A perfect last stride cannot help a disqualified athlete. This motivates a [separate opening test](OPENING.md). No change to this result will follow from it.
* **Cost.** The training collection used 337,127 commands for the handoff and 338,302 additional commands for matched checks. The RTX 5090 fitted eight outputs together in 52.10 s elapsed, including the parity check. Each received 1,024 updates of 256 sampled rows. Only the post-cue rows change its extra output. Verification and evaluation of 2,016 unique runs took 1,776,385 simulator decisions and 1,508 CPU seconds. No interpolation overlaps were flagged among the legal runs. See [generation](evidence/hand/receipt.json), [fit](evidence/stride/receipt.json) and [exams](evidence/stride-exam/receipt.json). Earlier spending to obtain Spring and screen interventions is additional.

From `extras` use `./run -m teacher.stride_scores` with the [shared simulator](https://github.com/waseem-m/the-impossible-olympics/tree/hurdle-clinic/extras/clinic) available. Every result above concerns development runs.
