# Third-party source provenance

[Gymnasium 1.3.0](gymnasium-LICENSE) and [Stable-Baselines3 2.9.2](stable_baselines3-LICENSE) are included with their original notices. [SOURCES](SOURCES) records upstream Git blob identities. The [project credits](../CREDITS.md) describe the versions, use and authorship. Lato has its [own notice](../stadium/fonts/OFL.txt).

The [extension PPO implementation](stable_baselines3/ppo/ppo.py) includes a local change. After constructing the PPO loss, it adds `auxiliary_actor_loss(policy_loss)` when that callback is defined. The upstream file recorded in SOURCES has Git blob `51863ffc1ee4c0d5d300a408f15f81158e347dfa`. Its [original copy](../../finals/vendor/stable_baselines3/ppo/ppo.py) remains in the Cat comparison. To inspect the five added lines from the repository root, run

```bash
git diff HEAD:finals/vendor/stable_baselines3/ppo/ppo.py HEAD:extras/vendor/stable_baselines3/ppo/ppo.py
```

The Living experiment uses a separate [policy evaluation wrapper](../fixed_race/interventions.py) to add its teacher penalty through the entropy term. [How Living learns](../../submission/README.md#how-living-learns-from-its-frozen-parent) describes that path.
