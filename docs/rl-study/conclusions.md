[Report home](README.md) · [Methods](methods.md) · [Athletes](athletes.md) · [Study index](index.md) · [Roadmap](roadmap.md)

# 7 · What we learned

## What the observations allow us to say

| Observed | Defensible interpretation | Open explanation and discriminating test |
|---|---|---|
| Original motor gain disappeared with new policies. | Uncertainty across training runs dominates this example. | A fortunate gait might matter. Replicate a predeclared gait-by-disturbance interaction on new runs. |
| Point moved more impressively than the whole swimmer. Some cats inverted and some walkers hopped. | An agent can satisfy an incomplete reward. | Compare body transport, energy and posture under paired single-term reward changes. |
| Standing dropped sharply after running and many students walked away. | Behavioural forgetting includes losing the response to “stay”. | Whether the representation was erased is unknown. Compare frozen features with a new readout and measure relearning versus fresh. |
| No student mastered marker jumps or low hurdles at the initial boundary. | Remembering old actions alone cannot supply a demonstrated solution to a missing skill. | Test whether earlier takeoff states or enough practice at later bars increase clean consecutive jumps. |
| Physical and projected bars each reduced safe passage in the old Academy. Virtual bars helped 4101 run. | A cue can trigger an entire movement pattern. Its effect depends on runner and endpoint. | Cross clocks, commands and isolated bars in a prospectively chosen cohort. Do not infer a general cue benefit from one selected policy. |
| Progressive initialization helped short race restarts. Academy relearned balance slower than fresh. | Transfer depends on the target and the price charged for prior experience. | Separate sample efficiency after initialization from end-to-end efficiency and match rate and optimizer resets. |
| Coaching strongly protected standing in scored students. The race counts are concentrated. | Retention looks promising. The average race effect is still unsettled. | Finish the predeclared paired analysis, including Direct, before deciding whether a larger memory is useful. |
| Spring transferred successful behaviour even to fresh students. | Expert answers supply information missing from weak histories. | Compare against the cost of obtaining an independent expert and different independent specialists. |
| Applying one output everywhere damaged racing. A stationary head preserved it. | Output isolation can avoid interference given an explicit task command. | Test rapid transitions without reset or a reliable command. |
| Late plus Copy and PPD each beat late continuation. | The athlete can recover an earlier strength while keeping some newer competence. | Independent specialist careers and ordinary KL controls are needed to claim a general advantage. |
| The rival gained on Relay, transferred poorly and lost its gain when sampling. | Success is specific to opponents and deployment rules. | Use held-out opponents and predeclare deterministic and stochastic objectives. |
| Memory 30 lost much of the new opponent skill. | Preserving predictions too strongly can limit adaptation. | Compare adaptive and uniform replay under equal label and compute budgets. |

The last column proposes possible tests. It does not change the [project roadmap](roadmap.md).

## If we started again

1. Define the competition verdict, speed, safety and intended gait before building shaping rewards. Include a failure taxonomy and an independent examiner from day one.
2. Budget for independent training seeds before collecting thousands of resets. Keep tuning, demonstration, checkpoint choice and final comparison keys separate. Archive model age, prior decisions, parent hashes, normalizers and reward versions.
3. Train a direct baseline and a difficulty curriculum alongside every skill curriculum. Plot progress against both total decisions and practice on the target event. Test acquisition at each boundary before calling a later failure forgetting.
4. Start each teaching experiment with a free rollback, continued PPO, a simple copying loss and an information-matched control. First measure whether a teacher has better answers. The 25-option last-bar screen saved an unnecessary training study.
5. Keep a small common cross-event evaluation panel and track labels, simulator branches, student decisions, optimizer work and deployment memory separately. Choose stories after reading all paired results.

# 8 · Contributions and limits

**Established methods applied here.** Gaussian and discrete PPO, REINFORCE, TD, GAE, domain randomization, curricula, behaviour cloning, supervised distillation and explicit rehearsal have substantial precedents. The [literature register](reading.md) separates these foundations from later inspiration.

**Adaptations and experimental contributions.** The most useful work is the combination of matched exposure and state-swapping, auditable movement rules, matched lesson budgets, explicit acquisition and loss tests, and a controlled comparison of earlier selves, external expertise and extra feedback. The failed motor replication and failed late corrections changed what the project could responsibly claim.

**Possible methodological ideas.** The restricted first-announcement game permits a particularly clear reach-weighted teacher and a version that uses only recorded choices. The combination of projected obstacles and prefix-matched trajectories offers a useful causal diagnostic. These are interesting project designs. Establishing algorithmic novelty would require more than a distinctive application or a literature list.

**Limits.** The work uses planar simulation with repeatable keys, restricted observations and finite horizons. Most extensions are development studies. Many specialists were selected after extensive search. One pretraining history, eight continuation seeds and hundreds of resets still represent one original career. Fixed outcome grids work because the runner and prefix are deterministic. The physical athlete cannot enumerate its entire continuous action space. Neither classroom success nor an adjusted interval implies transfer to real robots, new sports or other optimizers.

## December 31

Suggested 15 minutes following the [recorded scope decision](https://github.com/waseem-m/the-impossible-olympics/blob/c2eb8025cce0fa7b0f276519dfaa183010637913/ROADMAP.md). Keep swimming, the original physics study, seven-bar specialists and the detailed ablations for questions.

| Minutes | What to ask or show | Claim to defend |
|---|---|---|
| 0–2 | Show how six motor commands become a race. Ask how to spend 12.58 million decisions. | A training seed creates an athlete. A reset gives it another chance. |
| 2–6 | Compare Direct with school, then try the empty track with imaginary hurdles. Show the full Coach cohort available at presentation time. | The policy can use a cue in an unexpected way. Retention and acquisition need different tests. |
| 6–10 | Show two ages of Spring and the rematch, including Copy and ordinary KL. | A struggling specialist recovered more with its earlier answers than with equal extra PPO. The gain is conditional on this career. |
| 10–14 | Let the room choose a warning time. Reveal Relay, Switch and the feedback rival. Show a selected reversal and the sampled-policy result. | Alignment with motion matters. More feedback helped one deployment rule. |
| 14–15 | Ask what each teacher knew. | An earlier policy, another athlete and alternative futures supply different information. |

**Closing explanation.** We asked what an artificial athlete really learns. A swimmer showed how a reward can miss the sport. A school for hurdlers showed that practising separate skills does not guarantee they will combine. An earlier version of Spring helped a struggling specialist recover, while a rival learned from decisions it never took. The decisive question is where a better answer comes from, and whether the student can use it alone.

[Appendix A · Research roadmap](roadmap.md) · [Report home](README.md)
