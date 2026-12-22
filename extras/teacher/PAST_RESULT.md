# A second opinion at the last obstacle

**Neither switching to an older self nor averaging solved the third hurdle.** We kept every candidate at or below the original Academy decision budget. The earliest version, checkpoint 0 of Spring's final phase, won the practice choice among individual policies and the fresh test. It entered this phase with 8,650,752 earlier decisions. Returning to it is a free choice at deployment once that history exists.

[Plan](LAST_BAR.md) · [Practice](evidence/last-bar/summary.csv) · [336 fresh races](evidence/last-exam/exam.csv) · [Paired results](evidence/last-exam/paired.csv) · [Detailed geometry](evidence/approach/practice.csv)

In practice the runner completed 8/24 and the best exchange also completed 8/24. With foreknowledge of which exchange to use, 17 would have been possible. No fixed exchange met the required four-finish gain. We therefore skipped the four proposed fits. No later expert, new PPO run or new motion entered this decision.

| Previous experience used | Standard /24 | Shifted /24 | Total /48 |
|---|---:|---:|---:|
| Current, 960 | 3 | 10 | 13 |
| Most recent, 896 | 6 | 11 | 17 |
| Earlier, 768 | 12 | 8 | 20 |
| Start of this phase, 0 | 13 | 8 | **21** |
| Mean of three sets of weights | 8 | 10 | 18 |
| Mean of three commands | 8 | 8 | 16 |
| Switch to mean weights at 5.2 s | 3 | 9 | 12 |

The earlier athlete finished more often, yet on the eight races where both finished, 960 saved a median 40 milliseconds. Current won 11 comparisons, lost 15 and both failed 22 times. The shifted course changes spacing and height together. A higher obstacle on a different approach can coincide with an easier run. None of these [follow-up rules](evidence/last-exam/followup.csv) qualified the checkpoint combinations for replication.

**One borderline pass.** Native 2 ms physics and the independent geometry check counted a legal race for 960 on 441022. Interpolation between samples found about 0.006 mm of overlap. Excluding that one would lower 960 to 12/48. All other passes were clean in that sensitivity check.

## What should change instead?

We revisited **only the original 24 practice attempts** by Current. Of the 19 that cleared the first two bars, 11 made contact with the third. Matching the simulated hit to the closest capsule gives the leading left foot nine times, the leading left shin once, and the trailing right foot once. None of the seven approaches after two legal jumps to a 32 or 35 cm last bar ended in a legal finish. This is evidence about impact, not proof that the left motor caused it. An earlier right-leg push or missed takeoff can put the left foot in the wrong place.

That suggests a distinct experiment. Give the same controller a choice of small, temporary changes on approach to the last obstacle. Both legs should get equal opportunities in the search. Ask whether the athlete can identify a useful response from what it can sense **before** it hits. A time-only swap has already failed.

## Check the records

From `extras`, set `OLYMPICS_CLINIC_EXTRAS` to the absolute path of the [clinic branch's extras](https://github.com/waseem-m/the-impossible-olympics/tree/hurdle-clinic/extras) until the libraries share a checkout.

```sh
./run -m teacher.last_bar
./run -m teacher.last_chance
./run -m teacher.approach
```

Use `--run results/teacher/new-final` with the second command or `--run results/teacher/new-geometry` with the third to regenerate those records. Keep the earlier attempts, including their failures. The runner is one specialist on two layouts, so the unit of replication for a learning strategy remains one.
