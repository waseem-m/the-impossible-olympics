# Should I listen to the warning?

[Plan](DEFENCE.md) · [Pilot](PILOT.md) · [All scores](evidence/results/measures.csv) · [Paired contrasts](evidence/results/contrasts.csv) · [Opponent pairs](evidence/results/by-opponent.csv) · [Two selected replays](evidence/results/film.csv)

**Keep a fixed response as the practical baseline.** Relay has two seconds of notice before its left motors weaken. A selector can pass the warning through immediately or withhold it for up to two seconds. Physics never changes with this choice. During practice the selector sees the outcomes of all six responses. During the race it must decide once using the current state. The running policy and all rivals are frozen.

| Response | Reactive opponent, m | Survival | First 2 s after restoration, m | Same warning times shuffled, m |
|---|---:|---:|---:|---:|
| Immediate | 37.10 | 24.8% | 1.62 | 47.53 |
| Wait 1.2 s | 38.07 | 30.0% | 1.94 | 44.92 |
| Self-taught probabilities | 39.41 | 34.2% | 2.21 | 46.91 |
| Direct expected return | 39.31 | 34.9% | 2.23 | 47.35 |

The student averaged **1.34 m more** than the best fixed delay selected in practice. The prespecified interval was **−0.35 to +3.20 m**. Its differences against training with shuffled times (+0.32 m) and optimizing directly on the same information (+0.10 m) also span zero. We cannot establish that the learned selector, adversarial practice or the soft target is preferable. The 48.12 m hindsight ceiling assumes knowledge unavailable in a live race. In a deliberately selected gain and loss, delaying helped by 29.88 m and hurt by 25.23 m relative to immediate notice. Use the complete comparison to judge the strategy.

Reassigning the same times to other starts changed the effect of a 1.2 s delay versus immediate from +0.96 to −2.61 m. That pattern is useful evidence about timing. It cannot justify an all-purpose defence. Six new opponent pairs share 480 starts across 12 individual rivals. Eight fitting seeds share one training table. The intervals resample those groups and the starts within opponents. Recovery uses the change from restoration to two seconds later, carrying the last position forward after falls.

## Reproduce

In `extras`, use the project Python environment. With separate branches set `OLYMPICS_RIVAL_EXTRAS` and `OLYMPICS_CHOICES_EXTRAS` to the absolute `extras` directories of [timing-rival](https://github.com/waseem-m/the-impossible-olympics/tree/timing-rival) and [alternative-decisions](https://github.com/waseem-m/the-impossible-olympics/tree/alternative-decisions). The archived exam needs no refit.

```bash
./run -m unittest discover -s response -p 'test_*.py'
./run -m response.exam
./run -m response.uninterrupted
./live/run -m response.film ../results/response/example --preview
```

The preview reconstructs the two selected starts. Omit the last flag and use a new destination for a full render. The project keeps [400 training](evidence/school/receipt.json) and [480 test](evidence/exam/receipt.json) starts, 13 simulation branches per start. [96 fits](evidence/selectors/receipt.json) ran together on CUDA in 13.1 s, additional to CPU simulation. [Independent online play](evidence/live/receipt.json) matched all 480 selected branches of the first student. Another 12 unimpeded pairs were identical. Counterfactual teaching is a research extension based on expected return and course PPO opponents. The goal was to study a response to a fixed family of rivals. There was no joint motor training or equilibrium claim.
