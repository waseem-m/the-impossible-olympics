# Frozen-athlete performance audit

This audit asks which existing athletes run and hurdle well when they share the same test. A second question is why Leap sometimes looks stronger than a specialist runner. The findings come from new evaluations of frozen policies. The original Tier 1 results still answer their registered questions.

[Protocol and reproduction](PROTOCOL.md) · [Checkpoint inventory](evidence/entrants.csv) · [Screening results](evidence/screen-leaderboard.csv) · [Leaderboards](LEADERBOARDS.md) · [Confirmed training recipes](evidence/confirmed-recipes.csv)

## Cat scoring follow-up

The main running leaderboard uses raw displacement. Under the original Cat rule the clock continues through tumbles and inverted movement. For a deployment decision where falling matters, consult the [contact-based fall-aware pilot](CAT-FALLS.md) alongside the raw leaderboard. It found 69 support-defined falls in 576 selected running trials, all on Moon or Moon-to-ice. The six-event ordering stayed the same in this sample. The [reproducibility manifest](PROVENANCE.md) links the checkpoint files, configurations, code revisions and original receipts.

## Benchmark scope

The common screen covered **1,364 eligible checkpoint and deployment combinations** across 65,472 scheduled races. All scored after adapter validation. Screen each actor on the same 12 starts in two running and two hurdle tests. The 56-checkpoint confirmation includes top screen candidates, named specialists, and all matched Tier 1 core running seeds. It uses a separate set of 96 starts in nine running and four hurdle tests. It tests both bodies separately and keeps failures in the denominators.

Recorded exclusions cover other sports, incompatible action interfaces, composite selectors, and an unavailable direct checkpoint. The candidate census uses recoverable endpoints, published deployment ages and selected lineage checkpoints. Each result compares a frozen checkpoint with its own input features. Rankings are an athlete audit. For claims about training methods use matched decision budgets and independent training histories. See the [source exclusions](evidence/source-exclusions.csv) and [confirmation selection](evidence/confirmation-selection.csv).

## Which checkpoints to build on

| Goal | Best observed options on confirmation |
| --- | --- |
| Cat Earth speed | **Cat Earth-only 67129**, 153.98 m. Cat Earth-only 67112 came within 2.16 m, with a paired interval spanning zero. |
| Cat changing physics | **67112-T8**, 117.86 m across five changing schedules and 117.75 m with upright credit. Keep its same-parent **random-timing continuation** at 115.92 m as the essential control. This is a checkpoint comparison within one career. The locked three-seed Tier 1 results did not establish an overall advantage from rival practice. |
| Cat hurdles | **sprint/pace/896** finished 310/384 across four panels and led the combined-shift panel at 82/96. **finish/usual/1024** led familiar courses at 81/96 and won 224 head-to-head races against sprint/pace across the four panels, versus 144 losses, three shared wins and 13 shared failures. Keep both as candidates. |
| Biped Earth speed | **length/usual0/4096**, 87.98 m and 95/96 surviving. **Progressive PPO seed 4114** reached 87.07 m with about half the cumulative experience and survived 82/96. **Leap** remains a good stability control at 73.20 m and 96/96. |
| Biped changing physics | **Switch** led the five changing schedules at 43.85 m and survived 303/480. **Flux** led Moon-to-ice at 50.62 m and survived 65/96. In the broad changing average the two differed by 0.88 m [−1.16, +3.05]. Keep Switch as the first generalist candidate and Flux as a medley challenger. |
| Biped hurdles | **horizon/wide/1536** finished 375/384 across all four panels, including 93/96 with both changes. **Spring** remained faster on familiar courses. It won 79 of their 96 familiar head-to-heads. With spacing shifted, wide won 55/96. With both changes, wide won 57/96. Use wide as the robustness reference and Spring as the race-speed control. |

These are leaders among the confirmed shortlist. The smaller common screen can miss a strong policy whose best event was outside its four tests. All four hurdle panels reuse the same 96 keys, so 384 attempts represent 96 matched clusters.

## Why Leap can run well

![Leap’s running distance and survival on Earth and in the medley, with paired clock and ghost-cue checks](evidence/leap-diagnostics.png)

**Leap inherited its flat gait.** The deployed checkpoint is `allowance/room0/1280`, with 11,796,480 cumulative decisions. Its parent is `horizon/fast/256`. Leap's final practice stage began with that policy and froze the weights on the first 269 input channels, along with every actor bias and all downstream actor weights. It fitted correction weights for the extra height-dependent input block. The archive confirms that those original coefficients remain bit-identical at Leap's selected checkpoint and at `allowance/room0/1664`. The correction weights changed between the two checkpoints. The earlier `horizon/fast` stage already survived every Earth start at its initial snapshot in the 12-start screen. At successive available `allowance/room0` snapshots the Earth score stayed at 73.12 m on those same starts, while legal hurdle finishes varied. More training of the correction block could change jumps while leaving flat running fixed.

Without a physical hurdle or a ghost cue, the new correction inputs were zero in all **30,000** checked decisions. The inherited parent and Leap issued bit-identical commands on all 30,000 states when given Leap's clock floor. The terminal allowance checkpoint also matched exactly. The parent's original clock gave different commands on 14,988 of these inputs. The deployed interface's clock floor is therefore part of what needs to be retained in a deployment.

| Frozen checkpoint on Earth | Mean metres / 20 s | Survived / 48 | Mean active time | Metres by 2 s |
| --- | ---: | ---: | ---: | ---: |
| Leap | 73.26 | 48 | 20.00 s | 3.23 |
| Tempo | 77.12 | 42 | 18.69 s | 3.37 |
| Stride | 72.82 | 47 | 19.69 s | 3.98 |
| Switch | 62.34 | 48 | 20.00 s | 2.97 |
| Leap's parent, original clock | 67.31 | 48 | 20.00 s | 3.23 |
| Tier 1 T1, seed 86201 | 18.21 | 2 | 4.49 s | 5.61 |
| Tier 1 T1, seed 86202 | 12.28 | 0 | 3.73 s | 5.30 |
| Tier 1 T1, seed 86203 | 8.71 | 0 | 2.57 s | 5.38 |

Leap covered 3.23 m in the first two seconds and had an early torso pitch RMS of 0.24 radians. The three Tier 1 Earth Bipeds covered at least 5.3 m by two seconds and had pitch RMS between 0.46 and 0.54 radians. Leap's distance advantage over these three came with much greater survival, despite visibly slower initial acceleration. Tempo was faster while active and averaged 3.87 m more on Earth, with a 95% paired interval from a 1.03 m loss to a 7.87 m gain. Leap and Stride were close by distance. On Moon-to-ice, Leap averaged 26.39 m and survived 0/48. Flux averaged 50.11 m and survived 33/48.

**The display clock can change the outcome.** The following checks kept the same 20-second physical race. Giving Leap a 12-second observation clock cost 3.36 m [−3.67, −3.10] relative to the 20-second clock. Showing it a 40-second clock gained 6.00 m [5.86, 6.14]. Presenting ghost hurdle cues with collision-free ground cost 22.07 m [−29.32, −15.00] and reduced survival to 30/48. A visually faster Leap could be using a longer cue horizon. A hurdle-trained actor can also lose distance when it responds to obstacles, even when there are no physical bars. The ghost cue test used an approximate passage trigger and does not measure collision handling.

The wider panel agrees with the central comparison. Across 96 Earth starts, Leap finished all 96 and averaged **73.20 m**. Tempo averaged **75.76 m** and survived 82. Leap survived **0/96** Moon-to-ice starts and finished **2/96** on the familiar Tier 1 hurdles. Spring finished **91/96** on those same hurdles and survived all 96 Earth runs at **73.23 m**. A reliable Earth gait can coexist with weak hurdle qualification or poor response to a physics change.

[Diagnostic measurements](evidence/leap-diagnostic.csv) · [Paired effects and uncertainty](evidence/leap-contrasts.csv) · [Frozen weight audit](evidence/leap-ancestry.json)

## Tier 1 core comparison on the fresh starts

These means weight the same three independently trained checkpoints per arm equally. Earth has 288 starts per arm. The five changing events have 1,440 per arm.

| Body and training | Earth mean | Earth survival | Changing mean | Changing survival |
| --- | ---: | ---: | ---: | ---: |
| Cat Earth-only | 146.46 m | 288/288 | 102.50 m | 1,440/1,440 |
| Cat static varied | 103.03 m | 288/288 | 84.49 m | 1,440/1,440 |
| Cat switching | 88.18 m | 288/288 | 78.31 m | 1,440/1,440 |
| Biped Earth-only | 12.84 m | 5/288 | 11.74 m | 0/1,440 |
| Biped static varied | 16.88 m | 13/288 | 13.55 m | 1/1,440 |
| Biped switching | 14.79 m | 20/288 | 11.57 m | 0/1,440 |

The fresh Cat switching-minus-static estimate on changing events was **−6.18 m**. The three seed-level differences were −22.79, +12.15, and −7.90 m. This again leaves a consistent average ranking with substantial variability between training seeds. A weak leg for the entire race reverses the ranking. Earth-only reached 0.48 m, static varied 59.73 m, and switching practice 43.67 m. The Biped ranking still mostly reflects when athletes fall. One static-varied athlete survived one changing run on the new starts. This result belongs to the audit and carries no implication for past eligibility gates.

## Recipe comparison

| Recipe | Verified difference |
| --- | --- |
| Tier 1 Biped T1/T5/T6 | The matched protocol starts from fresh networks, without warning. It uses 9.0M decisions per core checkpoint, a speed and health reward with a quadratic action cost, 10 PPO epochs, discount 0.99, GAE 0.95 and a learning rate that decays from 0.0001 to 0.00001. A return ends at a fall. The next training pose occupies the rest of its scheduled slot. |
| Leap | Starts from a multistage hurdle-trained parent. The allowance stage freezes the inherited flat/reference actor and uses local obstacle range, phase and landing features, a remaining-time floor, and shaped clearance, forward progress and landing rewards. It uses discount 0.997, GAE 0.993, five PPO epochs, a learning rate of 0.000103 decaying to 0.000009, and exact checkpoint selection at round 1280. This creates different sensor access, optimization and ancestry from Tier 1. |
| Spring | Shares early specialist stages with Leap. The chosen checkpoint adds earlier range preview and uses pace, legal-clearance and finish shaping. Its 13,893,632 cumulative decisions and selection opportunities differ. Its strong hurdle score evaluates this entire recipe. |
| Tempo and Flux | Descend from the scaled Walker through physics training. Tempo specializes on Earth with health, upright and smoothness rewards. Flux is a medley continuation with earlier physics ancestors, shaped pace and a warning channel. The common test suppresses warnings, and the separate warning diagnostic restores them for a paired comparison. |

Historical recipe records and full checkpoint budgets are in the [roster and lineage](../rl-study/roster.md), [training ledger](../rl-study/ledger.md), and [Tier 1 running protocol](../../extras/tier1/PROTOCOL.md). The results cannot attribute a gain to one reward term or curriculum stage without a matched intervention.

## The clearest recipe difference to investigate

The strongest Biped hurdler, `horizon/wide/1536`, has a close archived control. The saved configurations for wide and `horizon/wideShort/1536` differ only in **GAE λ**, 0.995 versus 0.95. Both use γ = 0.998, seed 13001, the same 13,369,344 cumulative decisions, and the same `reserve/again/384` parent. All 13 tensors of their initial policy state match exactly. Both expose 413 inputs and use hurdle, pace, and finish shaping. On the new starts, wide gained **66 legal finishes** across the four panels (375 vs 309), a **17.19 percentage-point** difference [11.98, 22.40]. It also averaged **15.97 m** more on Earth with **96/96** finishes versus **51/96**. The configured difference is isolated within this archived pair. It remains a single training seed, and outcome-dependent trajectories can diverge during practice. Treat longer-horizon credit assignment as a high-priority replication candidate. [Configuration and tensor check](evidence/horizon-pair.json)

The fast Earth Biped `length/usual0/4096` used a long specialist lineage, 25.43M cumulative decisions, pace and finish shaping, and γ/λ of 0.9987/0.996. The fast Progressive 4114 policy used a low-to-full obstacle schedule with a 64-input interface, reached similar Earth distance at 12.58M decisions, and was less reliable. Switch and Flux had dedicated exposure to changed laws and small final continuation learning rates. Their initial motion is slower than the speed-focused baselines, but they withstand more disturbances. Those recipe differences are informative hypotheses, because reward, input information, checkpoint age and selection differ together. [Confirmed recipes](evidence/confirmed-recipes.csv)

## Recommended next comparisons

1. **Make the Biped stay up before optimizing disturbance timing.** Use Leap’s preserved gait, or its parent with the verified clock floor, as a stability control. Compare equal-budget warm starts from a stable checkpoint against fresh training. Track time before the first fall, realized exposure and progress after restoration. Keep Switch and Flux as frozen benchmarks for changing laws. Compare the same remaining-time and warning interfaces.
2. **Replicate the wide versus wideShort result.** Start from the same parent with fresh paired training seeds and fixed selection opportunities. Isolate λ and record legal finish rate, head-to-head wins and time among shared finishers. Compare graded curricula against direct race practice under equal decisions and separately report time on the final task.
3. **Keep both speed and reliability in hurdle work.** Use wide and Spring for Bipeds, and sprint/pace and finish/usual for Cats. Preserve the flat gait as a measurable skill when learning a local jump correction. Test the original frozen policy, continued PPO, frozen shared weights, and earlier-policy distillation under the same exposure. Judge every run legally, including failure or no winner.
4. **Keep same-parent controls for Cat robustness.** The selected 67112-T8 athlete is worth using. Its random-timing sibling and the original T6 parent let us measure a change without conflating ancestry. Test separate careers before promoting adversarial practice as a generally better training strategy.

The full comparison used 135,360 valid benchmark episodes and 98,985,007 simulator commands across screening and confirmation, plus 912 targeted Leap runs and the separate tensor check. Published receipts give 9.87 summed worker-hours for the main benchmark. Adapter retries and diagnostics are separate. Several archived candidates are actor-only exports. They support evaluating and initializing an actor. A true training resume requires the corresponding optimizer and critic state.

All results here come from inference and analysis. The original Tier 1 evidence remains in its original files.
