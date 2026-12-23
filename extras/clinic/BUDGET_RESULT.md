# What changed between 11 and 137 finishes?

**Spring is a hurdle specialist.** It inherited five earlier stages of practice and continued on a hurdle curriculum. Direct PPO began with random weights, then practised the full Academy race throughout. Our original demonstration used a selected version of Spring. Its 46/48 result was real, but the comparison hid two important differences, earlier practice and the choice of checkpoint.

[Watch Three Ages of Spring](films/Three_Ages_of_Spring.mp4) · [How we fixed the start](THREE_AGES.md). Before the reveal, vote for a checkpoint. In the 1/10-speed replay, red rings mark first contact at the third barrier. All three lanes share the same simulation clock, down to 2 ms.

![Spring at 16 ages and the Academy schedules](figures/budget/three-ages.png)

## A surprisingly weak version of Spring

Each row uses the same 48 [visitor starts](VISITORS.md) and the same 96 additional starts. The runner has 12 seconds for 24 metres. A legal finish requires three consecutive jumps over physical barriers. Speed is the mean of 24 m divided by each *legal* finishing time. It ignores failed attempts. [All 16 checkpoints](evidence/budget/spring.csv) · [All 2,304 trials](evidence/budget/specialist.csv.gz)

| Spring update | Inherited and current decisions | First 48 | New 96 | Total / 144 | Cleared two | Legal speed |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 8,650,752 | 23 | 47 | 70 | 144 | 3.20 m/s |
| 768 | 11,796,480 | 19 | 54 | 73 | 144 | 3.40 m/s |
| 896 | 12,320,768 | 12 | 35 | 47 | 144 | 3.42 m/s |
| **960** | **12,582,912** | **2** | **9** | **11** | **143** | **3.42 m/s** |
| 1,024 | 12,845,056 | 15 | 39 | 54 | 141 | 3.47 m/s |
| 1,152 | 13,369,344 | 34 | 67 | 101 | 141 | 3.48 m/s |
| **1,280** | **13,893,632** | **46** | **91** | **137** | **144** | **3.46 m/s** |
| 1,792 | 15,990,784 | 26 | 49 | 75 | 144 | 3.48 m/s |

The matched version cleared the first hurdle on every start. The 133 failures break down into **125 contacts after two legal jumps**, one earlier contact, five falls with two legal jumps and two attempts that failed the jump rule after two. The selected version still had seven contacts after two, while all other trials passed. At the last checkpoint 63 hit after two, four fell after all three legal jumps, one fell after two and one missed a legal jump after two. The status rule prioritizes contact when both a hit and a fall occur.

The matched checkpoint was unusually poor relative to both neighbours. The next 1,310,720 training decisions coincided with a gain of **126 finishes**, then the next 2,097,152 coincided with a loss of **62**. A different skill test or an earlier stopping rule could change the ordering. One trajectory cannot establish a general effect of training duration. A controlled test of longer practice needs repeated, matched careers.

## Where did the Academy stand?

First take all 16 graduates per schedule. Next evaluate just the leaders picked on the old 96-start final, including ties. Finally use the same historical selection rule for earlier checkpoints in every schedule. It sees only the 24 original development starts at each of 17 ages. The new races do not select the runner. All single-runner results below are out of 144. The second and third columns describe *all* graduates, while the last column asks whether a selected skill survived.

| Original schedule | All graduates / 2,304 | Graduates with any finish / 16 | Original leaders at graduation | Selected earlier age or final | Same runner at graduation |
|---|---:|---:|---|---|---:|
| Direct | 164 | 12 | 3309 · 30 | 3309, unit 24 · 45 | 30 |
| Progressive | 134 | 12 | 3304 · 25 | 3312, unit 80 · 31 | 19 |
| Sequential Academy | 10 | 3 | 3310 · 3 and 3311 · 6 | 3311, unit 104 · 6 | 6 |
| Mixed | 47 | 9 | 3306 · 8 and 3313 · 13 | 3315, unit 64 · 2 | 3 |
| Refreshers | 38 | 6 | 3301 · 17 | **3301, unit 112 · 64** | **17** |
| No vertical | 6 | 2 | 3314 · 5 | 3314, unit 120 · 7 | 5 |
| Run first | 65 | 7 | 3307 · 23 | 3307, unit 128 · 23 | 23 |

[Graduates by strategy](evidence/budget/schedules.csv) · [Every graduate](evidence/budget/graduates.csv) · [Earlier choices](evidence/budget/selected.csv) · [Every earlier trial](evidence/budget/earlier.csv.gz)

**Both headlines are possible.** Direct had the highest aggregate graduate count. Refreshers produced the strongest student under the earlier-age selection rule, yet ten of its 16 graduates finished none. The 64 came from one student with 11,010,048 decisions, by a rule designed after seeing the old learning curves. The leading completed student across all 112 graduates on these new starts would be Direct 3306 at 33. Picking it here would use the comparison set. The earlier choices are diagnostics, with one primary PPO seed per choice. None of these selected performers estimates a mean strategy advantage.

## Evidence and reproduction

The earlier archive had no checkpoint at update 960. [The reconstruction](lineage.py) repeated the **entire** phase with the original parent, random seeds, unchanged annealing and a shorter save interval. It reproduced all 15 overlapping checkpoint files byte for byte, the first rollout checksums and every non-time field in 1,792 progress records. Its 7,340,032 repeated decisions are verification cost. The [receipt](evidence/budget/receipt.json) records the ancestry and fingerprints. The 413-input specialist uses different previews, features, development tasks, optimization and rewards from the 64-input Academy. Matching actions does not equate those histories or their external development costs.

One of 16,128 graduate trials has a small between-sample sensitivity. For Refreshers 3309 on 424080 the interpolation test sees about 0.082 mm of overlap. Native physics and the independent geometry replay accept the official finish. Excluding that one changes Refreshers from 38 to 37 aggregate. The selected Refreshers student is unaffected. No selected earlier or specialist pass has this warning.

From the extras directory, use the repository environment and run

```sh
./run -m clinic.history
./run -m clinic.check_history
./run -m clinic.line_plot
./run -m clinic.check_history --run --out results/clinic/recheck --workers 2
```

The first three checks use the published trial records, means, hashes and figure. The last replays a first start for every archived graduate and selected student, the two first starts for every age of Spring and every flagged pass. Add `--every` with a different empty output to replay all 19,608 records, including the 168 rechecked selection starts. The [locked plan](BUDGET.md) explains the raw reproduction with the original training archive. The public actors contain the six deployment tensors. Optimizer states and the original unabridged training logs stay in the local research archive.

Verify the screening copy and regenerate a fresh master with

```sh
./live/run -m clinic.ages ../clinic/films --verify
./live/run -m clinic.ages ../results/clinic/another-master
```

The first command checks the hashes and re-simulates all three lanes. The second uses the CPU. For the optional NVENC path, set `OLYMPICS_RIVAL_EXTRAS` to the absolute path of the [timing branch's extras directory](https://github.com/waseem-m/the-impossible-olympics/tree/timing-rival/extras) in a sibling checkout until both branches are merged and add `--gpu` to the second command. Encoders can vary. The 1,773 frames and underlying trajectory records must agree.
