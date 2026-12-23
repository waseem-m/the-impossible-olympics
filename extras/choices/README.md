# Learning from alternative decisions

[Play the rival film](films/The_Rival_Rewinds.mp4) · [Show one start, then the full exam](The_Last_Call.html) · [Original timing study](https://github.com/waseem-m/the-impossible-olympics/pull/10)

A rival has one chance to announce a motor fault. During practice we can compute what would have happened at every legal time. Can a student learn from those alternatives and still make an ordinary decision when the race is live?

* **Improvement.** On 1,024 new Relay starts with 12 PPO parents, a [feedback student](RESULTS.md) shortened the runner's distance by 1.39 m over its parent, 0.65 m over extra PPO and 1.01 m over direct optimization on the same information. Sampling reversed the result. [Using only old scores](NOTEBOOK_RESULT.md) also helped on average, less consistently on a fresh block.
* **Acquisition.** That rival transferred poorly to another opponent. A **separate** experiment gave students practice against Switch. A student training only on Switch then learned to hinder it, but allowed the original runner 12.34 m more.
* **Retention and consolidation.** Add the old rival's predictions on its earlier Relay states. One policy then learned to challenge both runners without needing their identities. Full mixed practice was competitive when old outcome labels were available.

## One rival, two opponents

[Screen](SECOND.md) · [Plan fixed before testing](BOTH.md) · [All scores](evidence/both/scores/summary.csv) · [Paired contrasts and bounds](evidence/both/scores/contrasts.csv) · [Every parent](evidence/both/scores/seeds.csv) · [Uninterrupted games](evidence/both/live/played.csv)

The classroom start was fixed in advance (7105, 387500). On that start the new rival let Switch run **15.56 m farther**. Press **2** in [The last call](The_Last_Call.html) to see what happened across 192 new paired starts and 12 PPO seeds. Press **1** to go back. These are local results, with no live prediction required for the display.

| Practice | Relay, m | Switch, m | Equal-weight mean, m |
|---|---:|---:|---:|
| Original PPO rival | 37.83 | 42.93 | 40.38 |
| Switch only | 50.18 | 25.54 | 37.86 |
| Switch + memory 0.3 | 40.31 | 25.78 | 33.04 |
| **Switch + memory 3** | **37.93** | **28.56** | **33.25** |
| Switch + memory 30 | 37.97 | 36.50 | 37.23 |
| Full mixed practice | 40.24 | 25.74 | 32.99 |
| Two networks with identity | 37.83 | 25.54 | 31.69 |

Smaller distances mean stronger opponents. Deterministic deployment, reach-weighted counterfactual targets. The screening choice was memory 3. During practice the old policy teaches its original announcement probabilities. The penalty measures disagreement over first announcement times. This lets the learner preserve the old behaviour without consuming the original race scores again. [Technical detail](SECOND.md)

| Preregistered quantity | Estimate | Adjusted one-sided lower bound | Required lower bound |
|---|---:|---:|---:|
| Shorter Switch distance vs parent | +14.36 m | +10.63 m | > +6 m |
| Shorter Relay distance vs parent | −0.10 m | −0.61 m | > −2 m |
| Average reduction vs Switch-only | +4.61 m | +2.47 m | > +1 m |

**All three passed.** Each of the 12 parent families gained on Switch on average. Restricting to the eight parents outside the screening stage gave +13.66, −0.21 and +4.02 m respectively. The lower bounds use 24,000 crossed resamples of parent seeds and paired starts, with a 0.05/3 lower tail. Training tables are shared. These are conditional results on two known opponents.

**Limits.** The mean advantage over mixed practice was −0.25 m (descriptive 95% interval −2.06 to +1.16). Routing to two separate policies with known opponent identity was stronger. Even the direct-gradient student with memory gained 15.78 m on Switch while losing 0.49 m on Relay. The study supports using an earlier policy as a memory aid. It cannot establish that the particular feedback target is necessary, or that a new rival will generalize to a third runner.

## Work and reproduction

The extension reused two practice archives, 192 starts × 21 timings per runner. Its 120 fits used 256 updates each in three CUDA batches (22.75 s summed). The 8,064 new evaluation alternatives cost 17,417,656 simulator decisions and 6,906 CPU seconds. All 1,344 independent online replays matched the selected trajectories and outcomes. The [single-runner costs](RESULTS.md#what-did-it-cost) are separate. Models and results are stored under [evidence](evidence/).

Run inside `extras` using the project environment. In a separate checkout, set `OLYMPICS_RIVAL_EXTRAS` to the absolute `extras` folder on the [timing-rival](https://github.com/waseem-m/the-impossible-olympics/tree/timing-rival) branch. The checks below read frozen models and do not train.

```bash
./run -m unittest discover -s choices -t . -p 'test*.py'
./run -m choices.both_scores
./run -m choices.budget_scores --repeat
./run -m choices.cut repeat
./run -m choices.finale
```

[Course boundary](../../METHODOLOGY.md) · [PPO parent](https://github.com/waseem-m/the-impossible-olympics/blob/timing-rival/extras/rival/PROTOCOL.md) · [Feedback study](PROTOCOL.md). PPO and expected return are the course foundation. The feedback teacher is a project-specific adaptation inspired by SDPO. The old-policy penalty, extra counterfactual information and privileged routing controls are identified separately. This is a development experiment with frozen athletes.
