# The Timing Trap

**Can a rival beat the strongest clock by watching a runner's stride?** Yes for Relay. When it faced Switch, the same rival did worse than a clock. The reversal is the most useful part of the experiment.

[Play live](LIVE.md) · [Watch the 47-second film](films/The_Timing_Trap.mp4) · [Offline prediction game](booth/Timing_Challenge.html) · [Protocol](PROTOCOL.md) · [Training curves](EXPLORATION.md) · [Decision analysis](MATCH.md) · [Numerical evidence](evidence/)

![Results on the two runners](figures/comparison.png)

## Call the warning

A trained rival announces one warning between seconds 1 and 9. The biped then gets two seconds to prepare, seven seconds at 35% left-leg drive and the rest of a 20-second race at full power. Both bodies and the severity of the disturbance are fixed. The rival has one action at each opportunity, wait or announce. The biped sees its normal alerts. A fall fixes its position for the rest of the race.

The rival gets zero reward until the end, then minus the distance divided by 20. With no discounting, this makes shorter mean distance the objective. It takes a clock and seven measurements of motion and support. Only the clock remains in the matched time-only control. No actor sees reset IDs, rival outcomes or future motion. [The detailed rules](PROTOCOL.md) describe the deadline and what happens when a runner falls before it can receive a warning.

## The comparison

Each entry averages the same **512 new development starts** on a given runner. Learned rows include all 12 PPO seeds at the selected rate. Survival means still running at 20 seconds. In this game **lower distance favours the rival**. The clock was tuned separately for each runner on 256 practice starts. PPO trained on Relay alone.

| Choice of warning | Relay, m | Survival | Switch, m | Survival |
|---|---:|---:|---:|---:|
| Standard 3 s | 53.29 | 91.8% | 35.26 | 63.7% |
| Uniform over the 21 times | 50.57 | 81.3% | 38.40 | 64.3% |
| First left-only support | 53.24 | 89.6% | 33.94 | 60.0% |
| Best practice clock (7.4 s or 1.4 s) | 45.53 | 58.6% | **27.35** | **42.2%** |
| Time-only PPO | 46.08 | 56.2% | 41.48 | 60.1% |
| Runner-aware PPO | **37.74** | **25.7%** | 43.37 | 64.4% |
| Same PPO times reassigned across starts | 47.35 | 65.6% | 43.47 | 62.6% |
| Best choice knowing all outcomes¹ | 25.04 | 2.3% | 12.06 | 16.0% |

¹ A diagnostic lower bound. The best *single* clock in hindsight also happened to match the practice winner on each runner. [All metrics](evidence/challenge/summary.csv) · [Every seed](evidence/challenge/seeds.csv) · [Announcement frequencies](evidence/challenge/frequencies.csv)

**Relay passed both prespecified comparisons.** Relative to the clock, the learned rival cut distance by **7.79 m** (97.5% interval 6.47 to 9.10). Relative to exactly reassigning the same set of times, it cut **9.61 m** (8.72 to 10.46). The paired crossed bootstrap resampled starts and training seeds and recomputed reassignment within each draw. This allows for two primary contrasts and conditions on the practice data, chosen rate, frozen athlete and grid. [Bounds](evidence/challenge/benefit.csv)

**Switch exposed poor transfer.** The rival gave this runner **16.02 m more** than its tuned clock. It chose or defaulted to the deadline 75.7% of the time. Pairing helped by just 0.10 m (descriptive interval −0.17 to 0.38). This is a comparison to a runner-specific clock with practice on Switch. Even the ordinary warning restricted Switch to fewer metres than the transferred rival.

## Where did the advantage come from?

Imagine putting the rival's warning times in a hat. On Relay, drawing from that hat instead of using the best practice clock costs the rival 1.82 m. Matching each time to the right start earns 9.61 m. The net is 7.79 m. On Switch the mixture costs 16.12 m and matching recovers only 0.10 m. The fixed clock exposes the cost of choosing the wrong part of the race. The reassignment exposes the value of reading the runner.

![Contributions of the individual decisions](figures/moments.png)

Falling before a warning creates a subtle issue with this explanation. A runner that has already stopped is assigned the deadline. Permuting the recorded assignments could make even a fixed clock appear to read the runner. We built a [second clock](MATCH.md) that matches the rate of announcements **among runners still eligible**. Against it the Relay gain was 9.62 m. Replacing the clock with learned decisions in chronological order attributes 3.01 m of that gain to the 7.0 s decision. The attribution depends on that order and continuation. It identifies neither a causal sensor nor a universal vulnerable stride. [Full decomposition](evidence/window/means.csv) · [Decision by decision](evidence/window/decisions.csv)

The two-second recovery measure uses x(b + 2) − x(b), where b is restoration. Relay covered 1.68 m during that interval under the rival and 3.74 m under the fixed clock. Only 28.1% versus 62.7% reached restoration. The difference includes early falls. It cannot measure recovery ability among comparable survivors.

## How much practice did this take?

![PPO training and feedback](figures/trajectories.png)

We trained 48 rivals, two learning rates × two observation sets × 12 seeds. Both observation sets selected 0.001 on Relay. The original 7,864,320 decisions returned 444,865 terminal outcomes. A [reconstruction of every update](EXPLORATION.md) counts exactly which counterfactuals each fit saw. The challenge also integrates the stochastic policy over the possible stopping times. With sampling Relay moved 38.08 m on average, close to the deployed 37.74 m.

A finite table of deterministic simulator outcomes makes that much practice affordable. Each of the 21 times is replayed from reset. Until an announcement the athlete's path is shared, so only the chosen score is revealed to PPO. The five archived tables cost **48,384 races** and 107,493,367 motor commands before the extra audits and classroom examples. The two challenge tables alone contain 21,504 races. In **384 separate uninterrupted races**, live inference reproduced the decisions, position traces, distance and recovery. [Live comparisons](evidence/challenge/online.csv)

The study tests one-sided discrete PPO, partial observations, finite-horizon returns, exploration and a learned value baseline. These are [course methods](../../METHODOLOGY.md). This study does not train the runner or solve a two-player equilibrium. For the distinct question of robustness through adversarial training see [Pinto et al.](https://proceedings.mlr.press/v70/pinto17a.html). Our [follow-up](https://github.com/waseem-m/the-impossible-olympics/tree/alternative-decisions/extras/choices) asks what the rival misses when it receives just one outcome.

## Reproduce or present

Use the [project environment](../../README.md) and run from `extras/`. For a lecture, launch `rival/play` or download the film. The [film selection rule](SHOW.md) includes a successful attack and a failed transfer from a separate illustration set. Use the aggregate table for claims.

To audit the numerical release and replay the film, use fresh output paths.

```sh
./live/run -m unittest discover -t .. -s ../rival -p "test_*.py"
./run -m rival.archive --rebuild --unpack results/rival/portable
./run -m rival.trajectory
./run -m rival.validation --independent
./run -m rival.window
./run -m rival.figures
./run -m rival.show film results/rival/newcast --grid portable/grid --workers 2
./live/run -m rival.film ../rival/films --cast ../results/rival/newcast --verify
```

The archive contains numerical parameters, frozen tables and records. The reconstruction targets the pinned environment. Serialization may differ in other versions. The live game works directly with the supplied parameters. See [keyboard and independent live replay checks](LIVE.md).

To recreate the experiment from the two archived runners, use another clean checkout. This is a substantial CPU run. Existing tables are protected from replacement.

```sh
./run -m rival.collect school --runners leg --workers 3
./run -m rival.collect practice --workers 3
./run -m rival.game grid --workers 3
./run -m rival.evaluate grid freeze
./run -m rival.collect challenge --workers 3
./run -m rival.evaluate grid compare
./run -m rival.live_test grid --workers 3
```

The live environment runner is named `leg` for Relay and `all` for Switch. Report all seeds. Do not select on the challenge.
