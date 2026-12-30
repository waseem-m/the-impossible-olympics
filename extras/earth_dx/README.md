# Biped displacement on Earth

Can a fresh Biped learn to run with only signed forward displacement, as Blitz did?
This curiosity run is separate from the presentation, Tier 1 and the HPO dispatcher.

Five seeds (86201–86205) each train for 9,000,000 decisions. Each inherits the
[Earth T1 training setup](../tier1/PROTOCOL.md) with a freshly initialized policy.
Each command earns the change in horizontal position in metres, including the
last command before a fall. Backwards motion costs distance. Keep the native
Biped fall test, fixed 20-second windows, reset rules, observations and PPO
schedule. Set both PPO and the rollout buffer to γ = 1. T1 used γ = .99 and
forward speed plus a healthy bonus minus an effort penalty. The contrast
measures this whole recipe. It cannot isolate the effect of reward or discount.

## Fair comparison

* Pair 86201–86203 with their historical T1 runs. Verify initialization, training
  seed, architecture, optimizer settings, budget, first poses in training windows
  and checkpoint hashes. After falls, reset times can differ. Two source changes
  since T1 are a factored simulation step and an inactive optional PPO loss.
* The primary comparison uses the mandatory 9M endpoints. Also show 450k, 2.25M,
  4.5M and 6.75M without selecting a winner. The 450k T1 actor is recovered
  from its verified training state. The later four are archived policy files.
* Re-score both on the same 24 fresh Earth keys 91030100–91030123, using
  deterministic actions and checking reset-state hashes. Include all attempts
  in mean displacement. Stop at the first fall or 20 seconds. Count upright
  finishes separately. Compare speed only on common upright starts with at
  least 20 per training pair. This is a duration test, distinct from race rankings.
* Report each pair, the equally weighted mean change and the number of positive
  pairs. There are three training replicates. The 72 starts per condition are
  repeated measurements. Seeds 86204 and 86205 only describe new-run variability.
  Older specialists such as Stride and Tempo have different budgets or ancestry.

## Reproduce in a dedicated checkout

From `extras`, set `OLYMPICS_PYTHON` to the project interpreter and `REF` to the
archived Tier 1 `motor/biped` training directory. Use `./run` with assertions
enabled. No original evaluation keys, test receipts or warm starts are needed.

```sh
./run -m unittest -v earth_dx.test_experiment
./run -m earth_dx.controls "$REF"
for seed in 86201 86202 86203 86204 86205; do
    ./run -m earth_dx.worker "$seed" --archive "$REF" || exit 1
done
./run -m earth_dx.report
```

Individual seed commands can run concurrently once the archive link exists.
Reissuing the same command verifies committed blocks and resumes at the last
450k boundary. Each worker scores its own checkpoints immediately. The archived
comparison weights remain read-only. The run writes to
`results/artifacts/earth-dx-v1`. Use `./run -m earth_dx.report --watch` for
a self-updating `logs/earth-dx-v1/RESULTS.md` until all five seeds finish.
