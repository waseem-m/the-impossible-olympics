[Report home](README.md) · [Methods](methods.md) · [Athletes](athletes.md) · [Study index](index.md) · [Roadmap](roadmap.md)

# 7 · What we learned

## What the observations allow us to say

| Observed | Defensible interpretation | Open explanation and discriminating test |
|---|---|---|
| Original motor gain disappeared with new policies. | Uncertainty across training runs dominates this example. | A fortunate gait might matter. Replicate a predeclared gait-by-disturbance interaction on new runs. |
| Point moved more impressively than the whole swimmer. Some cats inverted and some walkers hopped. | An agent can satisfy an incomplete reward. | Compare body transport, energy and posture under paired single-term reward changes. |
| Standing dropped sharply after running and many students walked away. | Behavioural forgetting includes losing the response to “stay”. | Whether the representation was erased is unknown. Compare frozen features with a new readout and measure relearning versus fresh. |
| No student in the original sequential Academy mastered marker jumps or low hurdles at the initial boundary. | A weak early teacher cannot supply an already demonstrated solution to that missing skill. | Test whether earlier takeoff states or enough practice at later bars increase clean consecutive jumps. |
| Virtual obstacles rescued 4101. In the full short-clock probe cues helped 24 athletes and hurt 45. | A familiar cue can trigger a useful movement pattern for some runners. | Intervene on individual cues and foot contacts on fresh students before selecting examples. |
| Progressive initialization helped short race restarts. Academy relearned balance slower than fresh. | Transfer depends on the target and the price charged for prior experience. | Separate sample efficiency after initialization from end-to-end efficiency and match rate and optimizer resets. |
| Every Coach graduate retained standing. Race gains over Plain coexisted with inconclusive comparisons to Direct and Progressive. | Retaining standing is a reliable achievement here. Hurdle superiority over a race curriculum remains open. | Test the effect of preserving balance versus an equally strong unrelated auxiliary signal on a new cohort. |
| Stretching each lesson yielded 10/384 Coach finishes versus 101 for spending the extra time racing. | Time on the target and the order of practice both matter. Four careers leave wide uncertainty. | If duration becomes central, register more independent blocks and separate schedule length from learning-rate duration. |
| Spring transferred successful behaviour even to fresh students. | Expert answers supply information missing from weak histories. | Compare against the cost of obtaining an independent expert and different independent specialists. |
| Applying one output everywhere damaged racing. A stationary head preserved it. | Output isolation can avoid interference given an explicit task command. | Test rapid transitions without reset or a reliable command. |
| Late Spring recovered under Copy, KL and PPD. The first six independent careers missed the early skill threshold. | There is conditional recovery evidence and no basis for ranking PPD first. | First establish a repeatable source of skilled, later regressed athletes. Keep a free rollback and conservative PPO in the comparison. |
| Standardized selection changed Coach's ordering against Direct. Spring depended heavily on its preview. | Timing and observations matter to the individual. Their causal contribution to the difference between training strategies is unknown. | Repeat the controlled information comparison at an age where both controls have a chance to score. |
| Physics Coach stayed up on 17 medleys but travelled less across all changes. | Its early movements were slower. Supervision may teach caution, adaptation or both. | Compare speed-matched approaches and exchange controllers with the same recent history at the instant of change. |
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

**Two kinds of privileged learning.** The biped student combines four responses from its own parent while a sensor is withheld. The assisted hurdle student receives labels from another career. In the first case the student can exploit familiar skills. In the second the teacher can supply actions that the student has never discovered. A frozen racing head can preserve an old behaviour exactly without any transfer through shared weights.

**Limits.** The work uses planar simulation with repeatable keys, restricted observations and finite horizons. Most extensions are development studies. Many specialists were selected after extensive search. One pretraining history, eight continuation seeds and hundreds of resets still represent one original career. Fixed outcome grids work because the runner and prefix are deterministic. The physical athlete cannot enumerate its entire continuous action space. Neither classroom success nor an adjusted interval implies transfer to real robots, new sports or other optimizers.

## December 31

A 15-minute talk can follow one question throughout. **When is an athlete's own experience a good teacher?** Give the audience one choice before playback and a second one in the timing game. Keep swimming, the original sprint replication, seven-bar specialists and the longer ablations for questions.

| Minutes | On screen | Point to defend |
|---|---|---|
| 0–2 | Pause the [Blind Medley](https://github.com/waseem-m/the-impossible-olympics/blob/a108fe4ae27ebea5d4d42d7ccc7f1f69d414ce1b/extras/surprise/films/The_Blind_Medley.mp4). Pick Dark, Student or Informed. Play all 37 seconds, including the aggregate results. | One fixed start is an illustration. The student survives more medleys yet loses distance across all changes. |
| 2–5 | Show observations, six Gaussian motor commands and reward. Use the [algorithm comparison](curves.md#cat-algorithm-comparison). | Why PPO? Learning a distribution over continuous actions, estimating advantages with a critic and clipping updates fit the problem. The paired cat experiment motivates the choice within that task. |
| 5–8 | Ask how to spend 12.58 million decisions. Show the [paired results](figures/paired.png) and 4101 on an empty track with imaginary bars. | Standing stayed strong. The complete race sample removed the apparent advantage over Direct. Cues can change movement without physical contact. |
| 8–11 | Reveal [three ages of Spring](figures/selection.png), then compare rollback, PPO, Copy, KL and PPD. | How much was inherited? Restoring competence in one career is different from discovering it in six new careers. |
| 11–14 | Let the room time a motor fault. Reveal Relay and Switch, then the rival taught with alternative decisions. Include the sampling result. | Timing exploits the opponent. Replay supplies answers beyond the chosen action. The benefit depends on deployment. |
| 14–15 | Return to the student without a gauge. Would the audience pay 10.33 m of Earth speed for this survival profile? | Protecting, recovering, acquiring and combining are separate claims. |

For a live demonstration, keep the prerecorded fallback ready. Use a fixed reset to explain a mechanism, then show all matched starts. Never replace an inconvenient audience-selected result. The outstanding control tests affect how broadly we can explain recovery. The class presentation can already make the narrower claim.

[Appendix A · Research roadmap](roadmap.md) · [Report home](README.md)
