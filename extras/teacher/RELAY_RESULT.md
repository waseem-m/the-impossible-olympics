# The relay of one

[**Watch the relay**](films/Relay_of_One.mp4) · 49 seconds with sound

**One athlete, two versions, three hurdles.** A script that finished when neither component could finish alone then failed every single new exam. This is why we needed a test on new physical states. [Frozen diagnostic](THREE_JUMPS.md) · [fixed scripts and starts](order_check.py) · [full record](evidence/order/cases.csv) · [scores by layout](evidence/order/summary.csv)

## How to tell it

Nine checkpoints of Academy student 3302 scored **0/216** on 24 practice starts. At each cue, the athlete can change who controls it, but must keep its velocity, posture and footing. On start 105000005 the athlete began as its earlier self, switched to the graduate on seeing bar two at 4.040 s, then switched back at 6.456 s. The body and motors were identical to the relevant control until each switch. No simulator reset occurred between the jumps.

| Earliest control, then cues for bars two and three | Selected practice start | First bar / 144 new | Two in a row | All three | Legal finishes |
|---|---|---:|---:|---:|---:|
| 104 → 104 → 104 | Third bar contact | 38 | 4 | 0 | 0 |
| 128 → 128 → 128 | First bar contact, then fell | 64 | 3 | 0 | 0 |
| 104 → 128 → 104 | **8.544 s** | 38 | 2 | 0 | 0 |
| 104 → 128 → 128 | Fell at 21.35 m | 38 | 2 | 0 | 0 |
| 104 → 104 → 128 | **10.428 s** | 38 | 4 | 0 | 0 |

The first relay was deliberately chosen as the fastest new finish among the 768 targeted attempts. The slower, single-switch success shows that the specific middle switch was unnecessary to finish this reset. The two-switch sequence finished 1.884 s sooner. The first and second strategies both failed individually. [Five exact traces](evidence/order/example.csv) identify the trajectories by their motor and pose digests. The native and interpolation checks passed on the selected finish, which had only 0.222 mm of sampled clearance at its closest point.

## A direct check on selection

Each of **24 new reset vectors** faced all six assignments of heights to positions. We thus compare 144 conditions per script, grouped into 24 independent poses. Both starts that yielded a legal path during search had descending height. On that exact order only 3 of the 24 new poses gave the selected relay a legal opening. None had two legal jumps. Across all orders the two valid pairs of jumps came from different poses, both on the ascending course. Only ten trials even reached the third visual cue, some after disqualification. No paired win, against either staying with 104 or staying with 128 after the first switch, occurred on any pose. Neither comparison had a loss. [Results by reset](evidence/order/paired.csv)

| Strategy | Poses with zero successful openings | Two | Four | All six |
|---|---:|---:|---:|---:|
| Any start under 104 | 11 | 9 | 2 | 2 |
| Start under 128 | 1 | 16 | 5 | 2 |

Each opening height appears twice per pose. The initial controller cannot see the later order, so a pair of courses with the same first height has the same first approach. The graduate clears more opening jumps but still cannot put three together. A final switch can matter enormously for a favourable trajectory without addressing the more common failure upstream. The experiment isolates the particular switch scripts. It gives no evidence that a different selector could never work.

**Decision.** The search only found wins on two practice starts, below the six required for training. Keep this as an illustration of selection effects. Leave all five scripts frozen. Treat targeted improvements using a specialist and the independent self-improvement test on Spring separately.

**Cost.** 720 pose-order-script trials used 437,464 decisions. Another 78,438 decisions verified the 120 unmodified-order replays, and 5,314 recreated the example. The [receipt](evidence/order/receipt.json) includes 256.15 CPU seconds for these cases. This excludes the original [search](THREE_JUMPS.md) and any film generation. From `extras`, run `./run -m teacher.order_check` to verify, or `./run -m teacher.order_check --run results/teacher/order-repeat --workers 2` to integrate all cases again.
