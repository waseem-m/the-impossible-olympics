# Memory Coach pilot plan · 22 December

**Question.** What happens to the instruction to stand still when the same biped is rewarded for running? Use only new development fits. No championship starts or stored exam observations.

* Fix seeds 4001 and 4002. Train the first 60 slots of the Academy schedule at the original full-budget rates. The first 12 slots teach balance, the next 24 add a push, then 24 teach running. Test those boundaries on 24 new matched starts (400200–400223). This is a short interference test. It cannot estimate the graduation effect.
* At the end of balance, freeze the current actor. Keep the observations from its last four training rollouts (8,192 rows including exploration and failures). For every subsequent 256-decision PPO minibatch draw 64 of these states with replacement from a separate fixed RNG. Add the coefficient times half the average **sum** of squared differences between the old and current six unclipped action means. No loss on the critic or spread, no environment resets for the teacher, no action advice at inference. A zero coefficient does the same work with zero extra gradient.
* Try weights 0, 0.3, 3 and 30. Keep the earliest checkpoint that marks the end of the lesson as teacher regardless of its score. Check that teacher weights stay fixed, zero reproduces stock PPO, matched runs start equally, and keys never enter the buffer. Inspect balance, recovery, running and action drift. Avoid a winner that only stands still. Use a separate set of training seeds and reset keys for the main study. Document any further pilots before using them.
* Everything outside this loss follows [the existing PPO settings](../academy/PROTOCOL.md). Reproduce with the commands below from `extras/` in the [project environment](../../README.md). Set `OLYMPICS_PYTHON` to the interpreter when using an external Python environment. Use a fresh destination.

```bash
./run -m memory.train results/memory/pilot --pilot --workers 8
./run -m memory.grade results/memory/pilot --pilot --workers 8
```

**Source boundary.** Gaussian PPO is the [course baseline](../../finals/COURSE.md). [Policy Distillation](https://arxiv.org/abs/1511.06295) motivates matching teacher actions. [CLEAR](https://proceedings.neurips.cc/paper_files/paper/2019/hash/fa7cdfad1a5aaf8370ebeda47a1ff1c3-Abstract.html) combines behavioural cloning, replay and off-policy learning with new practice. Here the training-only replay supplies mean targets from a fixed earlier self. Only fresh rollouts supply PPO returns. This simpler research extension isolates one memory and never replays a return. Equal fixed unit covariance would give the squared-error loss as Gaussian KL. The athlete actually learns its own exploration spread, so we do not claim full distribution matching.

## Outcome and checks

See [the decision record](SELECTION.md) for the triggered extension and choice. The [cost ledger](evidence/pilots/cost.csv) counts all 16 fits, including reruns from scratch. Both unpadded [stock controls](evidence/pilots/stock-check.json) add 3,932,160 decisions. The total was 41,680,896 decisions, including unsuccessful practice. Both stock finals were byte-identical to the corresponding zero-weight checkpoint at 60 slots. They ran under different loads, so their elapsed times do not estimate overhead.

On a separate [alternating CPU benchmark](evidence/pilots/overhead.json), 56 forward and backward minibatches took a median 203.9 ms without the extra path, 254.5 ms with zero weight and 255.3 ms with positive weight. The benchmark uses real pilot observations, fixed synthetic residuals and fixed weights. It includes neither physics nor Adam steps. It exercises the same operations at coefficient 0.3. The medians do not estimate the end-to-end cost on another machine. [Saved-state action errors](evidence/pilots/drift.csv) are not behavioural pass rates.

```bash
./run -m memory.extend results/memory/pilot84
./run -m memory.extend results/memory/pilot84 --grade results/memory/pilot
./run -m memory.stock results/memory/stock
./run -m memory.stock results/memory/stock --check results/memory/pilot
./run -m memory.overhead results/memory/pilot/plain-4001 results/memory/timing-new.json
./run -m memory.pilots
```
