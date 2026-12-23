[Report home](README.md) · [Methods](methods.md) · [Athletes](athletes.md) · [Study index](index.md) · [Roadmap](roadmap.md)

# 7 · What we learned

## What the observations allow us to say

| Observed | Defensible interpretation | Open explanation and discriminating test |
|---|---|---|
| Earth-only Cats led the five changing races on average. They barely moved with weak motors for 20 seconds. | The exposure duration changes which skills a score rewards. | Compare a whole-race average and the two seconds after restoration. Neither isolates a controller. |
| Spring lost 23 net finishes when the middle bar moved. Vault exchanged 23 passes for 23 failures when heights changed. | Robustness to height and to spacing can differ. | These changes apply to individual policies and tested magnitudes. |
| Cat self-teaching improved on continued PPO, as did copying. Verified Coach declines also responded to old teachers. | Recovery is plausible after demonstrated competence. | Six fresh specialist roots failed the competence screen. General acquisition remains unresolved. |
| Neither set of rivals passed the full adjustment against both controls. | Difficult races alone cannot establish adaptive opposition or better teaching. | Inspect ordinary scores after removing the rival and count independent parents. |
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

The classroom slot runs from 09:45 to 09:55 in Israel. The [offline player](../../docs/tier1/OPEN.html) includes presenter notes, votes, selected excerpts and complete recordings. Use [the two experiments](../../docs/tier1/STUDY.html) to practise reading the evidence. Instructions for the separate live program are in [the course guide](../../extras/tier1/COURSE.md).

| Minutes | What to show | What to say |
|---|---|---|
| 0–1 | Waseem asks whether upside-down Atlas wins. | Rescore one trajectory. Check eight training triplets before claiming a fix. |
| 1–2½ | Explain six motor commands, exploration and PPO. | Five paired fits support a practical choice. Optimizer costs differed. |
| 2½–4½ | Predict the medley. Compare a short fault with a whole weak-leg race. | A filmed heat and the training averages can name different winners. |
| 4½–6½ | Doaa moves a single hurdle, then reveals Vault's paired finishes. | Same starts, different heights or spacing. Equal totals can hide changed results. |
| 6½–8 | Test an opponent as course designer and teacher. | A frozen opponent can challenge an athlete without improving it. |
| 8–9½ | Watch a Cat consult its earlier self. | Compare PPO, teacher, copying and free rollback. Recovery requires earlier competence. |

Reserve 30 seconds for transitions. Use the live Arena only if the room and time permit. Keep the result of an audience-selected race even if every runner falls.
