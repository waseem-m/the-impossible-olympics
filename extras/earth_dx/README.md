# Biped displacement on Earth

Can a fresh Biped learn to run with only signed forward displacement, as Blitz did?
This curiosity run is separate from the presentation, Tier 1 and the HPO dispatcher.

| Setting | A · historical Earth T1 | B · displacement | C · displacement |
|---|---|---|---|
| Reward | Speed + healthy bonus − effort | Signed metres | Signed metres |
| Discount γ | 0.99 | 1 | 0.99 |
| Training decisions per seed | 9M | 9M | 9M |
| Shared seeds | 86201–86203 | 86201–86203 | 86201–86203 |
| Additional paired seeds | — | 86204–86205 | 86204–86205 |

All three use the [Earth T1 training setup](../tier1/PROTOCOL.md) with fresh
initial weights. The displacement arms earn the change in horizontal position
in metres, including the last command before a fall. Backwards motion costs
distance. Keep the native Biped fall test, fixed 20-second windows, reset rules,
observations and PPO schedule. B sets γ to 1 for PPO and the rollout buffer.
C keeps the T1 discount. Its separate trainer preserves B's pinned source hashes.

## Comparisons

* C − A isolates the reward change on three paired seeds. This includes a large
  change in reward scale. It cannot separate scale from the removal of the
  healthy bonus and effort penalty. B − A changes both reward and discount.
  C − B isolates discount on five pairs. C was requested after early A/B
  evidence, so these comparisons are exploratory.
* Verify identical initialization for each matched seed, same optimizer settings
  and budget, first poses in training windows, and checkpoint hashes. Reset times
  after falls can differ. Two source changes since T1 are a factored simulation
  step and an inactive optional PPO loss.
* Use mandatory 9M endpoints. Also show 450k, 2.25M, 4.5M and 6.75M without
  selecting a winner. Recover A's 450k actor from the verified training state
  and use its archived policies for the later four measurements.
* Score deterministic actions on the same 24 fresh Earth keys 91030100–91030123
  and check reset-state hashes. Mean displacement includes all attempts. Stop
  at the first fall or 20 seconds. Count upright finishes separately. Compare
  speed on common upright starts only with ≥20 per training pair. This is a
  duration test, separate from fixed-distance rankings.
* Give every training seed equal weight. The starts are repeated measurements.
  The exploratory γ = 1 starts 86206–86210 used a superseded seed list. They
  stopped after the first 450k checkpoint and remain archived outside the
  matched groups, independent of performance.

## Reproduce in a dedicated checkout

From `extras`, set `OLYMPICS_PYTHON` to the project interpreter and `REF` to the
archived Tier 1 `motor/biped` training directory. Use `./run` with assertions
enabled. No original evaluation keys, test receipts or warm starts are needed.

```sh
./run -m unittest -v earth_dx.test_experiment earth_dx.test_discount
./run -m earth_dx.controls "$REF"
for seed in 86201 86202 86203 86204 86205; do
    ./run -m earth_dx.worker "$seed" --archive "$REF" || exit 1
    ./run -m earth_dx.discount "$seed" || exit 1
done
./run -m earth_dx.comparison
```

Individual seeds can run concurrently once the archive link exists. C checks
B's registration for its seed. Reissuing the same command verifies committed
blocks and resumes at the last 450k boundary. Each worker scores its own
checkpoints immediately. A's archived weights remain read-only. The two new
arms write to `results/artifacts/earth-dx-v1` and `results/artifacts/earth-dx099-v1`.

Use `./run -m earth_dx.comparison --watch` for a self-updating
`logs/earth-dx-v1/ABC.md` until the ten B and C careers finish. The original
A/B report remains available through `./run -m earth_dx.report`.
