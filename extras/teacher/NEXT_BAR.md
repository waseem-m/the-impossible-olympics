# Can a losing student put good jumps together?

**Acquisition extension · 22 December 2026.** [Stage A](ARCHIVE.md) includes two students from seed 3302 with **zero** legal finishes in 216 training races apiece. [Stage B](HIGHLIGHTS.md) has already tested learning from successful fragments. The question here is whether switching among old versions of **one athlete** can *create* an example of a whole legal race. There is no Spring, external teacher, policy update or guessed trajectory at this stage.

| Training archive · nine ages on the same 24 starts | Starts with at least one legal opening | At least two legal jumps | Legal finish |
|---|---:|---:|---:|
| Academy 3302 | 18 | 5 | 0 |
| Refreshers 3302 | 5 | 0 | 0 |

Each number counts unique start keys. Both schedules share one training seed. The [records](evidence/archive/starts.csv) show a much smaller opportunity for Refreshers. The selection of these two careers is deliberate. It says nothing about athletes with a rich supply of examples.

## Pilot, fixed before trying the exchanges

Use the original 24 **training** starts and nine ages from unit 64 to 128 by eights. Reproduce the whole-policy races, including hashes of commands and all poses. Try these extensions from the same reset.

* For each opening policy with a legal first jump **already adjudicable** at the first visible cue for bar two, try each of the eight other policies from that cue onward. The unchanged policy already provides a ninth option. At the first cue for bar three, branch again to each other policy from every path with two certified jumps, including eligible constant paths. Do not branch after a fall or use a decision after a censored prefix. Keep every originally successful path as a candidate.
* A cue means the first 8 ms observation with the corresponding bar visible. The teacher can track the physical hurdle index and examine the past verdict during training. Cross-check the upstroke of the local sensor. Require identical poses and commands up to that cue. From then on issue commands with the new policy on the continuing body. The athlete always receives the real 12-second clock, the original 64 observations and the same physics.
* For a compute control on each start, try the same **number** of other distinct age triplets, chosen uniformly without replacement from all 720 nonconstant scripts, RNG seeded by [67131, arm number starting at 0, key]. These may overlap a search script. The number is supplied by search, giving this control the same concentration of effort on promising starts. It receives no information on which ages worked. Execute its choices independently from reset. If the cue never arrives, the earlier policy stays active. A script may duplicate a path on a particular start. Report actual commands, unique trajectories and successes per reset. Extend neither approach after seeing results.

A search result is a teacher with privileged access to alternatives. The control also gets a best-in-hindsight score. Neither is a deployed success rate. Charge each simulation including original collection, validation, failed paths and any duplicate trajectories. Check all new legal paths with the native geometry replay and interpolation diagnostic. Keep both arms and all starts, including cases with no usable prefix.

Continue to a small, distinct student experiment only for a career with at least **six** different start keys yielding a legal demonstration under prefix search. Use fresh development starts, the strongest simple deployable relay from practice, and another estimate of the cost. Preserve the nine constant policies as baselines. If this fails, investigate what the archive lacks before spending more on the same supervision.

The checkpoint switches are a finite search procedure. This is an engineering and research extension inspired by [returning to promising states](https://arxiv.org/abs/2004.12919) and [learning from search](https://arxiv.org/abs/1705.08439). The original actors learned via Gaussian PPO. Finding a new legal trajectory establishes feasibility, and still leaves the question of whether a student can acquire it.
