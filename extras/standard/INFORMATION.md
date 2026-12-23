# Does access to Spring's extra observations help early learning?

**The pilot could not resolve it.** All eight students failed all 384 final races. Across all five ages there were 1,920 attempts and no legal finish. There is no legal finish speed to average. The preregistered rule for studying a larger cohort was not met under either schedule. We stopped.

## Controlled from initialization

Use a new 2 × 2 experiment. Contrast the native 64 readings with those readings **plus** Spring's 413 channels. Cross that choice with Direct PPO and the sequential Academy. Start both policies and critics from identical parameters within each of two new seeds. Both sides use a 477-input first layer, 64-unit hidden layers and zero initial weights on the last 413 inputs. In the control those inputs are always zero, and the weights stay zero. In the other arm those inputs become active on obstacle tasks, including virtual obstacles. There is no adaptive normalization. All four athletes have the same nominal parameter count. The extra input connections can only be used on one side, so the comparison includes that change in effective capacity.

Every student received 1,048,576 environment decisions and 28,672 Adam steps. Reuse the Academy body, commands, rewards, PPO parameters and relative learning-rate schedule. A short career spans 32 slots, one twelfth of ordinary training. Direct practises full races for all 32. Sequential spends 16 slots on earlier skills, then 16 on the race. Within each schedule, the first rollout digest (actions, rewards and returns), seed, settings, order and budgets agree across information arms. The training program checks every masked batch and the input weight norms.

Use the separate 24 development starts 9510000–9510023 on standard and shifted geometry. Every checkpoint faces both panels, at slots 0, 8, 16, 24, 32. No candidate selection. See [all checkpoints](evidence/pilot/aggregate.csv), [trials](evidence/pilot/all.csv.gz), [fixed rule](https://github.com/waseem-m/the-impossible-olympics/blob/c57bc43/extras/standard/PROTOCOL.md) and [implementation](https://github.com/waseem-m/the-impossible-olympics/blob/c57bc43/extras/standard/factorial.py).

| Schedule | Seed | Neutral · prefix | Added sensors · prefix | Neutral · metres | Added sensors · metres |
|---|---:|---:|---:|---:|---:|
| Direct | 5201 | 0.229 | 0 | 9.279 | 4.280 |
| Direct | 5202 | 0 | 0 | 5.882 | 6.706 |
| Sequential | 5201 | 0.021 | 0 | 7.893 | 3.714 |
| Sequential | 5202 | 0.021 | 0 | 7.382 | 4.544 |

Each row compares the same 48 attempts per final policy. Prefix is the mean number of consecutive legal hurdles from the start, out of three. The [decision](evidence/pilot/gate.json) required a gain of ten percentage points in completion for both seeds or half a hurdle in prefix for both, with no completion loss above ten points. The completion differences were zero. Prefix differences were non-positive.

**Valid with explicit qualifications** as a short screen. **Insufficient evidence to determine** the effect at the original budget. These learners barely reached the first hurdle. Removing channels from a competent specialist [severely disrupts it](HISTORY.md) but addresses dependence at deployment, a different question. An independent future test would first have to demonstrate nontrivial baseline clearance at the proposed measurement age, register adequate exposure and test several fresh paired training histories. There is no justification here for a wide hyperparameter sweep.

## Reproduction and exception record

The eight fits cost 8,388,608 decisions, 229,376 optimizer steps and 1.72 summed CPU hours. Scoring was separate. In the four-worker pilot, two evaluators attempted to save the same initial policy at once. One file creation failed. The initial weights in the cache matched the source byte for byte. All eight fits and seven complete score files were already intact. [Recovery](evidence/pilot/recovery.json) checked all 40 checkpoints, preserved those seven files and used the unchanged examiner for only the 240 missing 5201 Direct full-input trials in an isolated directory. No training was repeated. The failed attempt is preserved in the lab.

Run `python3 extras/standard/pilot_review.py` from this branch's root to check the released receipts, initialization and timing, per-age summaries, matched settings and decision. This needs only the Python standard library. The offline script cannot examine unshared policy weights.

For a fresh research reproduction with the private sources, use the [study instructions](https://github.com/waseem-m/the-impossible-olympics/blob/c57bc43/extras/standard/README.md) and `./run -m standard.factorial --workers 1` from its `extras` directory. One writer avoids the race. For the recorded interruption only, the [recovery script](pilot_replay.py) was run with `STANDARDS_OUT` pointing to a new, nonexistent absolute path. It accepts the original output directory as its sole argument and refuses to fit models.
