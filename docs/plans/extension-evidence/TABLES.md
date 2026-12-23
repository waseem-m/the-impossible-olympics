# Fixed-checkpoint comparisons

Generated from verified development receipts.

## A · Earth discount at 3M decisions

| Training seed | Finish baseline → γ .998 | Distance baseline → γ .998 | Mean survival baseline → γ .998 |
| ---: | ---: | ---: | ---: |
| 190451 | 0/12 → 0/12 | 4.03 → 9.04 m | 1.67 → 4.32 s |
| 190452 | 0/12 → 12/12 | 15.91 → 37.40 m | 5.33 → 20.00 s |

Raising γ changed the pooled 20-second finish rate by +50.0 pp, mean survival by +8.66 s, and mean distance by +132.9%. The extended endpoint met the original numerical screen. The original 900k decision remains the historical gate.

[Per-seed learning table](a-learning.csv) · [Curve areas](a-areas.csv) · [Cost and parity](a-cost.json)

## Leap · native noise at 900k decisions

| Training seed | Native finished | High noise finished | Native mean distance | High noise mean distance | Native versus frozen |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 190461 | 12/12 | 0/12 | 76.22 m | 5.94 m | +4.2% |
| 190462 | 12/12 | 0/12 | 69.67 m | 24.56 m | -4.8% |

Frozen Leap finished 12/12 at 73.15 m. Native noise missed the requirement of at least 5% more distance with retained completion in both seed pairs.

[Per-seed learning table](leap-learning.csv) · [Curve areas](leap-areas.csv) · [Cost and parity](leap-cost.json)

## B · Hurdle GAE at 1,536 updates

| Continuation seed | Wide · λ .995 | WideShort · λ .95 | Wide − WideShort | Race wins Wide / WideShort |
| ---: | ---: | ---: | ---: | ---: |
| 190501 | 33/48 | 39/48 | -12.5 pp | 5 / 38 |
| 190502 | 18/48 | 25/48 | -14.6 pp | 5 / 25 |
| 190503 | 31/48 | 18/48 | +27.1 pp | 29 / 8 |
| all | 82/144 | 82/144 | +0.0 pp | 39 / 71 |

| Panel | Wide legal | WideShort legal | Wide − WideShort |
| --- | ---: | ---: | ---: |
| ordinary | 16/36 | 21/36 | -13.9 pp |
| height | 17/36 | 21/36 | -11.1 pp |
| spacing | 25/36 | 18/36 | +19.4 pp |
| both | 24/36 | 22/36 | +5.6 pp |

| Exclusive failure | Wide | WideShort |
| --- | ---: | ---: |
| contact | 42 | 23 |
| landing fall | 0 | 0 |
| other fall | 16 | 37 |
| timeout | 0 | 0 |
| missed clearance | 4 | 2 |

Trapezoidal area under the legal-finish curves was 44.3% for Wide and 55.5% for WideShort over updates 0–1536. Applying the original numerical thresholds at the later fixed endpoint missed the screen. The original 384-update decision remains historical.
Frozen references on the same starts finished as follows. horizon/wide/1536 47/48, horizon/wideShort/1536 37/48, reserve/again/384 14/48.

[Curves](biped-gae/learning.csv) · [Final paired results](biped-gae/final-pairs.csv) · [Receipt manifest](biped-gae/manifest.csv)

## Measured cost

| Workload | New decisions | Repeated training decisions | Fit worker minutes, summed | Fit wall minutes | New replay or judging commands |
| --- | ---: | ---: | ---: | ---: | ---: |
| B | 28,311,552 | 9,437,184 | 274.9 | 46.0 | 3,517,186 |
| A | 8,400,000 | 900,000 | 57.7 | 28.9 | 123,306 |
| Leap | 900,000 | 450,000 | 10.9 | 5.5 | 120,000 |
| Frozen diagnostics | 0 | 0 | — | — | 428,035 |

B judging and parity closeout took about 2.0 min after fitting timestamps, and the registered frozen replay took 115.2 s. A and Leap including new judging took 29.3 and 5.9 min, respectively. Concurrent wall times overlap. Fit worker time includes exact replay of the earlier segment. Worker times use elapsed process durations with training and its checkpoint writes.
